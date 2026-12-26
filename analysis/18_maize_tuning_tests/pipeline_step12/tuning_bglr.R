# step12 G5: exact production MCMC budget, estimated mixture probability.
# Python passes only training labels; evaluation design is used after fitting.
if (.Platform$OS.type == "windows") {
    Sys.unsetenv(c("LC_ALL", "LC_CTYPE", "LANG"))
    invisible(Sys.setlocale("LC_ALL", ""))
}
if (getRversion() < "4.3.0") stop("step12 requires R >=4.3")
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 10L) stop("Expected: train_bin eval_bin labels_csv ntrain neval p model R2 seed library")
train_path <- args[[1]]; eval_path <- args[[2]]; y_path <- args[[3]]
ntrain <- as.integer(args[[4]]); neval <- as.integer(args[[5]]); p <- as.integer(args[[6]])
model <- args[[7]]; prior_R2 <- as.numeric(args[[8]]); seed <- as.integer(args[[9]])
lib <- args[[10]]
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
stopifnot(model %in% c("BayesB", "BayesC"), prior_R2 %in% c(.25, .5))
stopifnot(ntrain >= 3L, neval >= 1L, p >= 1L, !is.na(seed))
Sys.setenv(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
if (!requireNamespace("BGLR", quietly=TRUE)) stop("BGLR package unavailable")
if (!requireNamespace("coda", quietly=TRUE)) stop("coda package required for Geweke/ESS")
if (any(file.exists(c("predictions.csv", "fit_details.csv", "diagnostics.csv", "chain_varE.dat"))))
    stop("Refusing to overwrite an existing G5 run")
read_matrix <- function(path, nr, nc) {
    con <- file(path, "rb")
    on.exit(close(con))
    values <- readBin(con, what="numeric", n=as.double(nr)*nc, size=8L, endian="little")
    stopifnot(length(values)==as.double(nr)*nc, all(is.finite(values)))
    matrix(values, nrow=nr, ncol=nc)
}
X <- read_matrix(train_path, ntrain, p)
y <- read.csv(y_path, check.names=FALSE)$y
stopifnot(length(y)==ntrain, all(is.finite(y)), sd(y)>0)
nIter <- 20000L; burnIn <- 5000L; thin <- 5L
set.seed(seed)
started <- proc.time()[["elapsed"]]
# probIn=.5 and counts=10 define the initial Beta prior, NOT a fixed pi.
# BGLR BayesB/BayesC samples probIn by its built-in Beta full conditional.
fit <- BGLR::BGLR(
    y=y,
    ETA=list(list(X=X, model=model, R2=prior_R2, probIn=.5, counts=10)),
    R2=prior_R2, nIter=nIter, burnIn=burnIn, thin=thin,
    verbose=FALSE, saveAt="chain_", rmExistingFiles=FALSE)
# Evaluation features were not supplied to BGLR or to any model-selection step.
Xt <- read_matrix(eval_path, neval, p)
prediction <- as.numeric(fit$mu + Xt %*% fit$ETA[[1]]$b)
stopifnot(length(prediction)==neval, all(is.finite(prediction)))
write.csv(data.frame(eval_index=seq_len(neval)-1L, prediction=prediction),
          "predictions.csv", row.names=FALSE)
variance <- scan("chain_varE.dat", quiet=TRUE)
stopifnot(length(variance)==nIter/thin)
iterations <- seq_len(length(variance))*thin
post <- variance[iterations > burnIn]
stopifnot(length(post)==(nIter-burnIn)/thin, all(is.finite(post)))
diag_error <- ""
diag_result <- tryCatch({
    chain <- coda::mcmc(post, start=burnIn+thin, thin=thin)
    list(z=as.numeric(coda::geweke.diag(chain, frac1=.1, frac2=.5)$z),
         ess=as.numeric(coda::effectiveSize(chain)))
}, error=function(e) {
    diag_error <<- conditionMessage(e)
    list(z=NA_real_, ess=NA_real_)
})
parameter_file <- list.files(pattern=paste0("^chain_.*_par", model, "\\.dat$"))
stopifnot(length(parameter_file)==1L)
parameters <- read.table(parameter_file, header=TRUE, check.names=FALSE)
stopifnot(nrow(parameters)==nIter/thin, "probIn" %in% colnames(parameters))
pi_samples <- parameters$probIn[iterations > burnIn]
probability_estimated <- all(is.finite(pi_samples)) && sd(pi_samples)>0
converged <- is.finite(diag_result$z) && is.finite(diag_result$ess) &&
             abs(diag_result$z)<2 && diag_result$ess>200 && probability_estimated
write.csv(data.frame(
    component="residual_variance", geweke_z=diag_result$z, effective_size=diag_result$ess,
    abs_geweke_less_than_2=is.finite(diag_result$z) && abs(diag_result$z)<2,
    ess_greater_than_200=is.finite(diag_result$ess) && diag_result$ess>200,
    post_burnin_samples=length(post), diagnostic_error=diag_error,
    probIn_estimated=probability_estimated, probIn_posterior_mean=mean(pi_samples),
    pi_zero_posterior_mean=1-mean(pi_samples), probIn_sample_sd=sd(pi_samples),
    converged=converged), "diagnostics.csv", row.names=FALSE)
write.csv(data.frame(
    model=model, prior_R2=prior_R2, n_train=ntrain, n_eval=neval, n_markers=p,
    nIter=nIter, burnIn=burnIn, thin=thin, seed=seed,
    sigma2e=fit$varE, mu=fit$mu, elapsed_seconds=proc.time()[["elapsed"]]-started,
    BGLR=as.character(utils::packageVersion("BGLR")),
    coda=as.character(utils::packageVersion("coda")),
    R=R.version.string, converged=converged),
    "fit_details.csv", row.names=FALSE)
cat("step12_BGLR_COMPLETED\n")

