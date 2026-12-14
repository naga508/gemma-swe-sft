#!/usr/bin/env python3
"""Deterministic train/val split of the dev tasks.

The val set is held out: no trajectory harvested from a val task may enter
training. Split is by a stable hash of instance_id, so it is reproducible and
independent of task order.

Usage:
    python split_tasks.py --tasks /kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl \
                          --out-dir ./splits --val-pct 20
"""
import argparse
import hashlib
import json
from pathlib import Path


def bucket(instance_id: str) -> int:
    h = hashlib.sha256(instance_id.encode()).hexdigest()
    return int(h[:8], 16) % 100


def split(ids, val_pct):
    val = [i for i in ids if bucket(i) < val_pct]
    train = [i for i in ids if bucket(i) >= val_pct]
    return sorted(train), sorted(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-dir", default="./splits")
    ap.add_argument("--val-pct", type=int, default=20)
    args = ap.parse_args()

    ids = [json.loads(l)["instance_id"] for l in open(args.tasks) if l.strip()]
    train, val = split(ids, args.val_pct)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_ids.json").write_text(json.dumps(train, indent=2))
    (out / "val_ids.json").write_text(json.dumps(val, indent=2))
    # per-repo breakdown so the split isn't accidentally lopsided by repo
    from collections import Counter
    def repo_of(i): return i.rsplit("-", 1)[0]   # "owner__repo-1234" -> "owner__repo"
    print(f"total={len(ids)}  train={len(train)}  val={len(val)}  (val_pct={args.val_pct})")
    print("train repos:", dict(Counter(repo_of(i) for i in train)))
    print("val   repos:", dict(Counter(repo_of(i) for i in val)))
    print("wrote", out / "train_ids.json", "and", out / "val_ids.json")


if __name__ == "__main__":
    main()
