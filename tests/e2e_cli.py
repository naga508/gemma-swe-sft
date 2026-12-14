"""End-to-end CLI run on a mock dataset: tasks.jsonl + snapshots/<id>.tgz (some without .git)."""
import json, shutil, subprocess, sys, tarfile, tempfile, sysconfig
from pathlib import Path
kit = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="e2e_"))
src = Path(sysconfig.get_paths()["stdlib"])
sh = lambda c, cwd: subprocess.run(["bash", "-c", c], cwd=cwd, check=True, capture_output=True, text=True).stdout
(tmp / "data" / "snapshots").mkdir(parents=True)
rows = []
edits = [("json/decoder.py", "def py_scanstring(", "def py_scanstring(", "    \"\"\"Scan the string s for a JSON string.", "    \"\"\"Scan the string s for a JSON string (patched)."),
         ("json/encoder.py", "", "", "        self.skipkeys = skipkeys", "        self.skipkeys = bool(skipkeys)"),
         ("json/__init__.py", "", "", "    if not isinstance(s, (bytes, bytearray)):\n        raise", "    if not isinstance(s, (bytes, bytearray, memoryview)):\n        raise")]
for k in range(9):
    iid = f"org__proj-{k}"
    repo = tmp / "build" / iid
    shutil.copytree(src / "json", repo / "json", ignore=shutil.ignore_patterns("__pycache__"))
    sh("git init -q && git config user.email a@b.c && git config user.name t && git add -A && git commit -qm base", repo)
    rel, _, _, old, new = edits[k % 3]
    p = repo / rel
    t = p.read_text()
    if old not in t:
        continue
    p.write_text(t.replace(old, new, 1))
    patch = sh("git diff", repo)
    sh("git checkout -- .", repo)
    if k % 4 == 3:
        shutil.rmtree(repo / ".git")                 # snapshot without .git
    with tarfile.open(tmp / "data" / "snapshots" / f"{iid}.tgz", "w:gz") as tf:
        tf.add(repo, arcname=iid)
    rows.append({"instance_id": iid, "repo": "org/proj", "base_commit": "abc", "problem_statement": f"Issue {k}",
                 "hints_text": "", "patch": patch, "test_patch": "", "created_at": "2025"})
(tmp / "data" / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=tmp, check=True, capture_output=True, text=True).stdout
print(run(kit / "split_tasks.py", "--tasks", "data/tasks.jsonl", "--out-dir", "splits", "--val-pct", "20").strip().splitlines()[-1])
train = json.load(open(tmp / "splits" / "train_ids.json")); val = json.load(open(tmp / "splits" / "val_ids.json"))
out = run(kit / "synth_trajectories.py", "--tasks", "data/tasks.jsonl", "--snapshots-dir", "data/snapshots",
          "--ids", "splits/train_ids.json", "--out", "data/sft_synth.jsonl")
print(out.strip().splitlines()[-1])
recs = [json.loads(l) for l in open(tmp / "data" / "sft_synth.jsonl")]
assert len(recs) == len(train), (len(recs), len(train))
assert not {r["instance_id"] for r in recs} & set(val), "val leaked into training data"
print(run(kit / "tests" / "test_mask.py", tmp / "data" / "sft_synth.jsonl").strip().splitlines()[0])
print(f"E2E OK: {len(rows)} tasks -> train {len(train)} / val {len(val)}, {len(recs)} trajectories, no val leakage")
shutil.rmtree(tmp, ignore_errors=True)
