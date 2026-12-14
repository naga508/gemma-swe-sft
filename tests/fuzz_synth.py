"""Fuzz synth_trajectories against real code: random multi-site patches on a stdlib package.
Invariant: every emitted trajectory's edits reproduce the reference patch exactly
(synthesize() checks this itself; here we re-check independently by replaying the tool calls)."""
import json, random, shutil, subprocess, sys, tarfile, tempfile, sysconfig
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_trajectories import synthesize
from sft_common import load_system_prompt

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = random.Random(0)
src = Path(sysconfig.get_paths()["stdlib"])
tmp = Path(tempfile.mkdtemp(prefix="fuzz_"))
repo = tmp / "repo"
for pkg in ("json", "email", "logging", "http"):
    shutil.copytree(src / pkg, repo / "lib" / pkg, ignore=shutil.ignore_patterns("__pycache__"))
sh = lambda c, cwd=repo: subprocess.run(["bash", "-c", c], cwd=cwd, check=True, capture_output=True, text=True).stdout
sh("git init -q && git config user.email a@b.c && git config user.name t && git add -A && git commit -qm base")
snap = tmp / "snap.tgz"
with tarfile.open(snap, "w:gz") as t:
    t.add(repo, arcname="r")
files = [p for p in sh("git ls-files '*.py'").split() if (repo / p).stat().st_size > 2000]
system = load_system_prompt()

stats, bad = Counter(), 0
for k in range(N):
    sh("git checkout -q -- . && git clean -fdq")
    touched = rng.sample(files, rng.choice([1, 1, 2, 3]))
    for rel in touched:
        lines = (repo / rel).read_text().splitlines(keepends=True)
        for _ in range(rng.choice([1, 2, 3, 5])):
            i = rng.randrange(len(lines))
            ind = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            op = rng.choice(["mod", "ins", "del", "dupe"])
            if op == "mod" and lines[i].strip():
                lines[i] = lines[i].rstrip("\n") + "  # fixed\n"
            elif op == "ins":
                lines.insert(i, f"{ind}_x{k} = None\n")
            elif op == "del" and lines[i].strip() and not lines[i].rstrip().endswith(":"):
                del lines[i]
            elif op == "dupe":                       # common duplicated line -> uniqueness pressure
                lines.insert(i, f"{ind}return None\n" if ind else "\n")
        (repo / rel).write_text("".join(lines))
    if rng.random() < 0.2:
        (repo / "lib" / f"newmod_{k}.py").write_text(f"VALUE = {k}\n")
    if rng.random() < 0.2:
        (repo / "tests").mkdir(exist_ok=True)
        (repo / "tests" / f"test_{k}.py").write_text("def test_x():\n    assert True\n")
    sh("git add -N .")
    patch = sh("git diff")
    expected = {}
    for line in sh("git diff --name-only").split():
        if not line.startswith("tests/"):
            expected[line] = (repo / line).read_text()
    sh("git reset -q && git checkout -q -- . && git clean -fdq")
    task = {"instance_id": f"fz_{k}", "repo": "fuzz/fuzz", "problem_statement": "fuzz", "patch": patch}
    rec, why = synthesize(task, snap, system, max_hunks=40)
    if rec is None:
        stats["DROP " + why] += 1
        continue
    stats["ok"] += 1
    # independent replay of the trajectory's own tool calls on a clean tree
    state = {}
    for m in rec["messages"]:
        for tc in m.get("tool_calls") or []:
            a = json.loads(tc["function"]["arguments"])
            name = tc["function"]["name"]
            if name == "write_file":
                state[a["filepath"]] = a["content"]
            elif name == "edit_file":
                cur = state.get(a["filepath"]) or (repo / a["filepath"]).read_text()
                assert cur.count(a["old_string"]) == 1, ("non-unique/missing old_string", k)
                state[a["filepath"]] = cur.replace(a["old_string"], a["new_string"], 1)
            elif name == "run_command":
                assert "tests/" not in a["command"] or "grep" in a["command"]
    if state != expected:
        bad += 1
        print("MISMATCH", k, sorted(set(state) ^ set(expected)) or "content")
print(dict(stats))
print(f"replay mismatches: {bad} / {stats['ok']}")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if bad else 0)
