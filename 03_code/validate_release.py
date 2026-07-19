#!/usr/bin/env python3
"""Validate VideoRAPL counts, schemas, identifiers, splits, results, hashes, and privacy."""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, re
from pathlib import Path

TASKS={"task_ffmpeg_decode_codec","task_ffmpeg_encode_codec","task_ffmpeg_resolution","task_ffmpeg_task_type","task_ffmpeg_transcode_target","task_vlc_resolution","task_workload_all","task_youtube_resolution","exploratory_video_vs_baseline"}
INDEX_TASKS=TASKS|{"multi_task_summary","not_applicable"}
TEXT={".csv",".json",".md",".py",".yaml",".yml",".cff",".toml",".ini",".txt"}
FORBIDDEN={
 "personal_windows_path":re.compile(rb"[A-Za-z]:[\\/](?:Us"+rb"ers|Documents and Settings)[\\/]",re.I),
 "linux_home_path":re.compile(rb"/ho"+rb"me/[^/\s]+/",re.I),
 "legacy_file_id":re.compile(rb"fi"+rb"le_[0-9a-f]{16}",re.I),
 "collection_compact_timestamp":re.compile(rb"2026"+rb"04\d{2}[_T]\d{6}"),
 "collection_iso_timestamp":re.compile(rb"2026-"+rb"04-\d{2}T\d{2}:\d{2}:\d{2}"),
}
def rows(path):
 with path.open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))
def lines(path):
 with path.open("rb") as h:return max(sum(b.count(b"\n") for b in iter(lambda:h.read(4*1024*1024),b""))-1,0)
def sha(path):
 d=hashlib.sha256()
 with path.open("rb") as h:
  for b in iter(lambda:h.read(4*1024*1024),b""):d.update(b)
 return d.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--release-root",type=Path,default=Path(__file__).resolve().parent.parent);p.add_argument("--privacy",action="store_true");a=p.parse_args();root=a.release_root.resolve();fail=[];ev={}
 controlled=list((root/"01_data/raw/controlled_ffmpeg").rglob("*.csv"));manual=list((root/"01_data/raw/manual_sessions").rglob("*.csv"));raw=controlled+manual
 ev.update(controlled_traces=len(controlled),manual_traces=len(manual),raw_rows=sum(lines(x) for x in raw))
 if (len(controlled),len(manual),ev["raw_rows"])!=(472,117,1142410):fail.append("raw counts")
 header=next(csv.reader(raw[0].open(encoding="utf-8-sig")));ev["raw_columns"]=len(header)
 if len(header)!=33 or "elapsed_time_s" not in header or {"timestamp_iso","run_id","file_id"}&set(header):fail.append("raw schema")
 manifest=rows(root/"01_data/metadata/trace_manifest.csv");ids=[r["trace_id"] for r in manifest];batches={r["collection_batch_id"] for r in manifest}
 if len(manifest)!=589 or len(set(ids))!=589 or len(batches)!=13:fail.append("trace manifest")
 if any(not (root/r["release_path"]).is_file() for r in manifest):fail.append("trace paths")
 for batch in batches:
  orders=[int(r["run_order_in_batch"]) for r in manifest if r["collection_batch_id"]==batch]
  if sorted(orders)!=list(range(1,len(orders)+1)):fail.append(f"batch order {batch}")
 windows=rows(root/"01_data/processed/window_manifest.csv");ev["windows"]=len(windows)
 if len(windows)!=40163 or {"file_id","run_id","elapsed_s"}&set(windows[0]):fail.append("window manifest")
 with (root/"01_data/processed/window_features.csv").open(encoding="utf-8-sig",newline="") as h:features=len(next(csv.reader(h)))-1
 if features!=83:fail.append("feature count")
 for task in TASKS:
  td=root/"01_data/splits"/task;required=["assignments.csv","split_summary.json"]+[f"{s}_{k}.csv" for s in ["train","val","test"] for k in ["files","windows"]]
  if any(not(td/n).is_file() for n in required):fail.append(f"split files {task}");continue
  sets={s:{r["trace_id"] for r in rows(td/f"{s}_files.csv")} for s in ["train","val","test"]}
  if (sets["train"]&sets["val"])|(sets["train"]&sets["test"])|(sets["val"]&sets["test"]):fail.append(f"split leakage {task}")
 if list((root/"02_results").rglob("splits")):fail.append("duplicate result splits")
 for ref in (root/"02_results").rglob("split_reference.json"):
  data=json.loads(ref.read_text(encoding="utf-8"))
  for item in data["files"].values():
   target=root/item["path"]
   if not target.is_file() or sha(target)!=item["sha256"]:fail.append(f"split reference {ref}")
 index=root/"02_results/RESULTS_INDEX.csv"
 if index.is_file():
  index_rows=rows(index)
  for row in index_rows:
   target=root/row["artifact_path"]
   if row["task_id"] not in INDEX_TASKS or not target.is_file() or sha(target)!=row["sha256"]:fail.append("results index");break
 figures=root/"02_results/figures"
 bad_fig=[p.relative_to(root).as_posix() for p in figures.rglob("*") if p.is_file() and p.suffix.lower() not in {".png",".svg",".pdf",".md"}]
 if bad_fig:fail.append("figure tree content")
 for py in (root/"03_code").rglob("*.py"):
  try:ast.parse(py.read_text(encoding="utf-8-sig"),filename=str(py))
  except SyntaxError:fail.append(f"python parse {py}")
 req=sha(root/"03_code/requirements.txt").upper();ev["requirements_sha256"]=req
 if req!="420B5EA561271A6EE56BEAAA94AC1503D48E28EEAD5C840D69B788916D86D278":fail.append("requirements")
 if a.privacy:
  hits=[]
  for path in root.rglob("*"):
   if not path.is_file() or (path.suffix.lower() not in TEXT and path.suffix.lower() not in {".npz",".pt",".pth",".joblib",".pkl"}):continue
   data=path.read_bytes()
   for name,pattern in FORBIDDEN.items():
    if pattern.search(data):hits.append({"path":path.relative_to(root).as_posix(),"pattern":name})
  ev["privacy_hits"]=hits
  if hits:fail.append("privacy")
 print(json.dumps({"status":"PASS" if not fail else "FAIL","evidence":ev,"failures":fail},indent=2));return 0 if not fail else 1
if __name__=="__main__":raise SystemExit(main())
