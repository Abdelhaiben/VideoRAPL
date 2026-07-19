#!/usr/bin/env python3
"""Inspect the public manifests, canonical split, and safe NPZ shape without training."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--task", default="task_ffmpeg_decode_codec")
    args=parser.parse_args(); root=args.release_root.resolve()
    traces=rows(root/"01_data/metadata/trace_manifest.csv")
    windows=rows(root/"01_data/processed/window_manifest.csv")
    assignments=rows(root/f"01_data/splits/{args.task}/assignments.csv")
    assigned={row["trace_id"] for row in assignments}
    joined=sum(row["trace_id"] in assigned for row in windows)
    with np.load(root/"01_data/processed/window_sequences.npz", allow_pickle=False) as payload: shape=tuple(payload["X"].shape); dtype=str(payload["X"].dtype)
    print(json.dumps({"traces":len(traces),"windows":len(windows),"task":args.task,"task_windows":joined,"sequence_shape":shape,"sequence_dtype":dtype},indent=2))
    return 0
if __name__ == "__main__": raise SystemExit(main())
