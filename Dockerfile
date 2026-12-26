# Container with CropMetaCast 1.0 and everything it can use: predict, train and the raw-data tools of
# cropmetacast.prepare, built from environment.yml (not built or tested in the release environment; see CHANGELOG).
#   docker build -t cropmetacast .
#   docker run --rm -v "$PWD":/work -w /work -v /path/to/PlantMPA_models_v1.0:/models -e CROPMETACAST_MODELS=/models \
#       cropmetacast predict --species rice --genotype my.vcf.gz --out results/
#   docker run ... cropmetacast prepare --species rice --genotype-input reads/ --out prepared/ --threads 8
# Mount a cache folder at /cache to keep downloaded references and indexes between runs.
FROM mambaorg/micromamba:1.5.10
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN sed -i '/^  - pip:/,$d' /tmp/environment.yml \
 && micromamba install -y -n base -f /tmp/environment.yml \
 && micromamba clean --all --yes
COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/CropMetaCast
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN python -m pip install --no-deps --no-cache-dir /opt/CropMetaCast
ENV CROPMETACAST_CACHE=/cache
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "cropmetacast"]
CMD ["--help"]
