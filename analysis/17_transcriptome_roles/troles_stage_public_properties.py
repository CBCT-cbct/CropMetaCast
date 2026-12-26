"""Copy existing locked public atlas property rows without parsing trait values."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

PUBLIC = {"CUBIC_leaf", "CUBIC_kernel", "WiDiv", "Rice210", "Canola_RIPR", "AMP_kernel"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    sources = [root.parent / name / "out/setup/properties_P1_P5.csv" for name in ("atlas", "atlas_ext")]
    ownership = [PUBLIC - {"Canola_RIPR", "AMP_kernel"}, {"Canola_RIPR", "AMP_kernel"}]
    destination = root / "out/tables/atlas_properties_public.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    records = []
    for source, selected in zip(sources, ownership):
        # Only the header is inspected here; all field values remain strings.
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
        if "dataset" not in header:
            raise RuntimeError(f"No dataset column: {source}")
        for field in header:
            if field not in fields:
                fields.append(field)
        records.append(dict(path=str(source), sha256=sha(source), datasets_selected=sorted(selected)))
    temporary = destination.with_suffix(".csv.partial")
    seen = set()
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for source, selected in zip(sources, ownership):
            with source.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("dataset") not in selected:
                        continue
                    # An internal row is discarded before any value is parsed,
                    # counted, printed, summarised, or retained in the output.
                    key = (row.get("dataset"), row.get("compound_id"))
                    if key in seen:
                        raise RuntimeError("Duplicate public property key across locked sources")
                    seen.add(key)
                    writer.writerow({field: row.get(field, "") for field in fields})
    temporary.replace(destination)
    provenance = root / "out/audit/atlas_properties_public_provenance.json"
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(),
        operation="String-only streaming filter of existing locked atlas inputs; no new AG statistic",
        public_datasets=sorted(PUBLIC), sources=records, output=str(destination), output_sha256=sha(destination),
        internal_rows="Discarded before numerical parsing; no internal values or counts reported"),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
