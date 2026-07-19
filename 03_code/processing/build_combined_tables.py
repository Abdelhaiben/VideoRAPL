#!/usr/bin/env python3
"""Build canonical combined sample tables from public VideoRAPL traces."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release_paths import DATA_ROOT

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    manifest_path = args.data_root / "metadata" / "trace_manifest.csv"
    output_root = args.data_root / "derived"
    output_root.mkdir(parents=True, exist_ok=True)
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        traces = list(csv.DictReader(handle))
    handles = {name: (output_root / f"{name}_samples.csv").open("w", encoding="utf-8", newline="") for name in ["all", "ffmpeg", "manual"]}
    writers = {}
    count = 0
    try:
        for trace in sorted(traces, key=lambda row: row["trace_id"]):
            source = args.data_root.parent / trace["release_path"]
            with source.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                if not writers:
                    output_header = ["trace_id", "release_path", "dataset_branch"] + header
                    writers = {key: csv.writer(value, lineterminator="\n") for key, value in handles.items()}
                    for writer in writers.values(): writer.writerow(output_header)
                prefix = [trace["trace_id"], trace["release_path"], trace["dataset_branch"]]
                for row in reader:
                    combined = prefix + row
                    writers["all"].writerow(combined)
                    writers[trace["dataset_branch"]].writerow(combined)
                    count += 1
    finally:
        for handle in handles.values(): handle.close()
    print(f"Wrote {count:,} canonical sample rows to {output_root}")
    return 0
if __name__ == "__main__": raise SystemExit(main())
