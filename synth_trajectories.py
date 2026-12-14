#!/usr/bin/env python3
"""Synthesize expert demonstration trajectories from the reference patches.

Each dev task in tasks.jsonl carries its reference fix (`patch`). For every TRAIN
task this script:
  1. extracts the repo snapshot (snapshots/<id>.tgz, frozen at base_commit),
  2. turns the reference patch into the tool calls an expert agent would make:
       localize (git grep) -> read the region (sed) -> edit_file per hunk
       -> py_compile -> git diff -> submit_patch -> one-line summary,
  3. EXECUTES every command in the snapshot, so each tool result is a real output,
  4. VERIFIES the edits reproduce the reference patch byte-for-byte (otherwise drops
     the task), and
  5. writes OpenAI-style {messages, tools} records for SFT.

Limits (by design): there is no pytest step, because running repo tests needs the
harness sandbox's dependency setup, and the assistant text between tool calls is
templated. Real passing rollouts (collect_trajectories.py) supply genuine test runs
and reasoning; mix both sources for training.

Usage:
  python synth_trajectories.py --tasks $DATA/tasks.jsonl --snapshots-dir $DATA/snapshots \
      --ids splits/train_ids.json --out data/sft_synth.jsonl
  python synth_trajectories.py --selftest
"""
import argparse
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import (TOOLS, MAX_STDOUT, build_user_prompt, cmd_result, load_system_prompt,
                        read_jsonl, tool_call, workspace_layout, write_jsonl)

# Files the harness strips from agent patches; never demonstrate editing them.
PROTECTED = re.compile(
    r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|conftest\.py|pytest\.ini|pyproject\.toml|tox\.ini|"
    r"setup\.cfg|\.pytest\.ini|sitecustomize\.py|usercustomize\.py)$|(^|/)(tests?|testing)/")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
DEF_RE = re.compile(r"\b(def|class)\s+(\w+)")


# ----------------------------------------------------------------- patch parsing
DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def normalize_patch_text(patch):
    """Accept the patch however the dataset stores it: list of lines, CRLF endings, or a
    single line with literal backslash-n escapes (double-encoded JSON)."""
    if isinstance(patch, list):
        patch = "\n".join(patch)
    if not isinstance(patch, str):
        return ""
    patch = patch.replace("\r\n", "\n")
    if "\n" not in patch and "\\n" in patch:
        try:
            patch = json.loads('"' + patch.replace('"', '\\"') + '"')
        except json.JSONDecodeError:
            patch = patch.replace("\\n", "\n").replace("\\t", "\t")
    return patch


def parse_patch(patch):
    """Unified diff -> [{old, new, hunks:[{old_start, old_len, section, lines:[(tag,text)]}], binary}].
    Hunk bodies are consumed by their header line counts, so a removed line that itself
    starts with '-- ' is never mistaken for a file header. Works with or without
    'diff --git' lines."""
    files, cur, hunk = [], None, None
    o_left = n_left = 0
    for line in normalize_patch_text(patch).split("\n"):
        if hunk is not None and (o_left > 0 or n_left > 0):
            if line.startswith("\\"):                 # "\ No newline at end of file"
                continue
            tag = line[:1] if line else " "          # some tools drop the space on blank context lines
            if tag not in " +-":
                hunk = None                          # malformed/truncated hunk: fall through to headers
            else:
                hunk["lines"].append((tag, line[1:]))
                if tag in " -":
                    o_left -= 1
                if tag in " +":
                    n_left -= 1
                continue
        if line.startswith("\\"):
            continue
        m = DIFF_GIT_RE.match(line)
        if m:
            cur = {"old": m.group(1), "new": m.group(2), "hunks": [], "binary": False}
            files.append(cur)
            hunk = None
            continue
        if line.startswith("--- "):
            if cur is None or cur["hunks"]:          # plain unified diff without 'diff --git'
                cur = {"old": None, "new": None, "hunks": [], "binary": False}
                files.append(cur)
            p = line[4:].split("\t")[0].strip()
            cur["old"] = None if p == "/dev/null" else re.sub(r"^a/", "", p)
            continue
        if line.startswith("+++ ") and cur is not None:
            p = line[4:].split("\t")[0].strip()
            cur["new"] = None if p == "/dev/null" else re.sub(r"^b/", "", p)
            continue
        if line.startswith(("Binary files", "GIT binary patch")) and cur is not None:
            cur["binary"] = True
            continue
        m = HUNK_RE.match(line)
        if m and cur is not None:
            o_left = int(m.group(2)) if m.group(2) is not None else 1
            n_left = int(m.group(4)) if m.group(4) is not None else 1
            hunk = {"old_start": int(m.group(1)), "old_len": o_left, "section": m.group(5).strip(), "lines": []}
            cur["hunks"].append(hunk)
    # drop mode-only / rename-only entries (no content change to demonstrate)
    return [f for f in files if f["hunks"] or f["binary"]]


def split_clusters(hunk, min_gap=2):
    """git merges nearby changes into one hunk; an agent would make one small edit per
    change site. Split at context runs >= min_gap lines, cutting each run in the middle so
    no sub-hunk's context reaches into another's changed lines."""
    lines = hunk["lines"]
    idx = [i for i, (t, _) in enumerate(lines) if t in "+-"]
    if not idx:
        return []
    groups, start = [], idx[0]
    for a, b in zip(idx, idx[1:]):
        if b - a - 1 >= min_gap:
            groups.append((start, a))
            start = b
    groups.append((start, idx[-1]))
    cuts = [0] + [(groups[k][1] + groups[k + 1][0] + 1) // 2 for k in range(len(groups) - 1)] + [len(lines)]
    subs = []
    for k in range(len(groups)):
        seg = lines[cuts[k]:cuts[k + 1]]
        old_before = sum(1 for t, _ in lines[:cuts[k]] if t in " -")
        subs.append({"old_start": hunk["old_start"] + old_before,
                     "old_len": sum(1 for t, _ in seg if t in " -"),
                     "section": hunk["section"], "lines": seg})
    return subs


def occurs_once(content, s):
    """True if s occurs exactly once, counting OVERLAPPING matches (str.count does not)."""
    i = content.find(s)
    return i != -1 and content.find(s, i + 1) == -1


def minimal_edit(content, hunk):
    """Smallest (old_string, new_string) around the hunk's changes that is unique in content."""
    lines = hunk["lines"]
    changes = [i for i, (tag, _) in enumerate(lines) if tag in "+-"]
    if not changes:
        return None
    lo, hi = min(changes), max(changes)
    max_before, max_after = lo, len(lines) - 1 - hi
    for total in range(0, max_before + max_after + 1):
        for b in range(0, min(total, max_before) + 1):
            a = total - b
            if a > max_after:
                continue
            window = lines[lo - b: hi + 1 + a]
            old_lines = [t for tag, t in window if tag in " -"]
            new_lines = [t for tag, t in window if tag in " +"]
            # both sides need >=1 line: "\n".join([]) == "" would leave a pure deletion's
            # newline behind (an empty line) -- extend to a context line instead
            if not old_lines or not new_lines:
                continue
            old, new = "\n".join(old_lines), "\n".join(new_lines)
            if old.strip() and occurs_once(content, old):
                return old, new
    return None


DEF_LINE_RE = re.compile(r"^(\s*)(?:async\s+)?(def|class)\s+(\w+)")


def first_change_line(h):
    """1-indexed old-file line number of the hunk's first changed line."""
    n = h["old_start"]
    for tag, _ in h["lines"]:
        if tag in "+-":
            return n
        n += 1
    return n


def enclosing_def(content, line_no):
    """(kind, name) of the def/class that contains old line `line_no`, or None.
    git's hunk header is often the PREVIOUS function, so resolve it from the source."""
    lines = content.splitlines()
    if not lines:
        return None
    i = min(max(line_no - 1, 0), len(lines) - 1)
    target = lines[i]
    indent = len(target) - len(target.lstrip()) if target.strip() else 10 ** 6
    m = DEF_LINE_RE.match(target)
    if m:
        return m.group(2), m.group(3)
    for j in range(i - 1, -1, -1):
        m = DEF_LINE_RE.match(lines[j])
        if m and len(m.group(1)) < indent:
            return m.group(2), m.group(3)
        s = lines[j]
        if s.strip() and not s[0].isspace() and not s.lstrip().startswith(("#", "@", ")", "]", "}")):
            if not m:
                return None          # hit module-level code first: change is not inside a def
    return None


def pick_needle(fp, content):
    h = fp["hunks"][0]
    d = enclosing_def(content, first_change_line(h))
    if d:
        return f"{d[0]} {d[1]}"
    for want in "- +":
        for tag, t in h["lines"]:
            if tag == want and len(t.strip()) >= 8:
                return t.strip()[:60]
    return None


def merged_regions(hunks, pad=6, gap=10, cap=2, max_len=60):
    """Line ranges to read before editing: each hunk +/- pad lines, nearby hunks merged,
    at most `cap` ranges of at most `max_len` lines (the agent prompt asks for ~40-line reads)."""
    regs = []
    for h in sorted(hunks, key=lambda x: x["old_start"]):
        s, e = max(1, h["old_start"] - pad), h["old_start"] + max(h["old_len"], 1) + pad
        if regs and s <= regs[-1][1] + gap:
            regs[-1][1] = max(regs[-1][1], e)
        else:
            regs.append([s, e])
    return [[s, min(e, s + max_len)] for s, e in regs[:cap]]


# ----------------------------------------------------------------- execution
def run(cmd, cwd, timeout=60):
    """Run a command the way the agent would; `python` maps to this interpreter."""
    real = re.sub(r"(^|[;&|]\s*)python(?=\s)", lambda m: m.group(1) + shlex.quote(sys.executable), cmd)
    try:
        env = dict(os.environ, PYTHONPYCACHEPREFIX=os.path.join(tempfile.gettempdir(), "synth_pyc"),
                   PYTHONDONTWRITEBYTECODE="1", GIT_PAGER="cat")
        p = subprocess.run(["bash", "-c", real], cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, env=env)
        return p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return "", "timeout", 124


def extract_snapshot(tgz, dest):
    with tarfile.open(tgz) as t:
        try:
            t.extractall(dest, filter="data")
        except Exception:
            t.extractall(dest, filter="tar")
    for root, dirs, files in os.walk(dest):
        if ".git" in dirs or ".git" in files:
            return Path(root)
    # plain source tree (no .git): use the single top dir if there is one, and make it a repo
    entries = [p for p in Path(dest).iterdir()]
    top = entries[0] if len(entries) == 1 and entries[0].is_dir() else Path(dest)
    _, err, rc = run("git init -q && git config user.email a@b.c && git config user.name synth "
                     "&& git add -A && git commit -qm base", top)
    return top if rc == 0 else None


def pick(options, key):
    return options[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(options)]


T_LOCATE = ["The issue centers on `{n}`. Locating where it is defined.",
            "Searching for `{n}` to find where the behaviour is produced.",
            "Finding the code behind `{n}` before reading anything."]
T_READ = ["Reading the relevant region of `{p}`.", "Reading the code around the change site in `{p}`.",
          "Looking at the surrounding code in `{p}` to understand the contract."]
T_EDIT = ["Applying the minimal change in `{p}`.", "Editing `{p}` where the wrong behaviour is produced.",
          "Making the smallest fix in `{p}`."]
T_NEWFILE = ["Creating `{p}`, which the change requires."]
T_VERIFY = ["Checking that the edited files still compile.", "Compile-checking the edited files."]
T_DIFF = ["Reviewing the diff: it should touch only source files.", "Checking the final diff before submitting."]
T_SUBMIT = ["The diff is minimal and touches only source files. Submitting.", "Change verified. Submitting the patch."]


# ----------------------------------------------------------------- one task
def synthesize(task, snapshot_tgz, system_prompt, max_hunks=12):
    """Return (record, None) or (None, drop_reason)."""
    iid = task["instance_id"]
    files = [f for f in parse_patch(task.get("patch", "")) if f["new"] or f["old"]]
    if not files and task.get("patch"):
        return None, "unparseable_patch"
    if not files:
        return None, "empty_patch"
    if any(f["binary"] for f in files):
        return None, "binary"
    if any(f["new"] is None for f in files):
        return None, "deletes_file"
    files = [f for f in files if not PROTECTED.search(f["new"])]
    if not files:
        return None, "only_protected_files"
    if sum(len(f["hunks"]) for f in files) > max_hunks:
        return None, "too_many_hunks"

    work = Path(tempfile.mkdtemp(prefix="synth_"))
    try:
        repo = extract_snapshot(snapshot_tgz, work / "snap")
        if repo is None:
            return None, "no_repo_in_snapshot"
        run("git config user.email a@b.c && git config user.name synth", repo)

        msgs = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user_prompt(task["repo"], task["problem_statement"],
                                                              task.get("hints_text", ""), workspace_layout(repo))}]
        n = [0]

        def call(text, name, args, result):
            n[0] += 1
            cid = f"call_{n[0]}"
            msgs.append({"role": "assistant", "content": text, "tool_calls": [tool_call(cid, name, args)]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": result})

        # 1. localize: one batched git grep
        originals = {f["new"]: (repo / f["new"]).read_text(encoding="utf-8")
                     for f in files if f["old"] and (repo / f["new"]).exists()}
        if any(f["old"] and f["new"] not in originals for f in files):
            return None, "edited_file_missing_in_snapshot"
        needles = [(pick_needle(f, originals[f["new"]]), f) for f in files if f["old"]]
        needles = [(nd, f) for nd, f in needles if nd][:3]
        if needles:
            parts = [f"git grep -nF {shlex.quote(nd)}" + (" -- '*.py'" if f["new"].endswith(".py") else "")
                     + " | head -20" for nd, f in needles]
            cmd = " ; ".join(parts)
            out, err, rc = run(cmd, repo)
            call(pick(T_LOCATE, iid).format(n=needles[0][0]), "run_command", {"command": cmd},
                 cmd_result(out, err, rc))

        # 2. read each edited file's region(s)
        for f in files:
            if f["old"] is None:
                continue
            regs = merged_regions(f["hunks"])
            expr = ";".join(f"{s},{e}p" for s, e in regs)
            cmd = f"sed -n '{expr}' {shlex.quote(f['new'])}"
            out, err, rc = run(cmd, repo)
            call(pick(T_READ, iid + f["new"]).format(p=f["new"]), "run_command", {"command": cmd},
                 cmd_result(out, err, rc))

        # 3. edits (applied in memory, then written to disk)
        final = {}
        for f in files:
            path = repo / f["new"]
            if f["old"] is None:                                    # new file
                content = "\n".join(t for h in f["hunks"] for tag, t in h["lines"] if tag == "+") + "\n"
                call(pick(T_NEWFILE, iid).format(p=f["new"]), "write_file",
                     {"filepath": f["new"], "content": content},
                     json.dumps({"status": "ok", "filepath": f["new"], "size": len(content.encode())}))
                final[f["new"]] = content
                continue
            content = path.read_text(encoding="utf-8")
            for h in (s for hk in f["hunks"] for s in split_clusters(hk)):
                edit = minimal_edit(content, h)
                if edit is None:
                    return None, "no_unique_anchor"
                old, new = edit
                before = content
                content = content.replace(old, new, 1)
                diff = "".join(difflib.unified_diff(before.splitlines(True), content.splitlines(True),
                                                    f"a/{f['new']}", f"b/{f['new']}"))
                call(pick(T_EDIT, iid + str(h["old_start"])).format(p=f["new"]), "edit_file",
                     {"filepath": f["new"], "old_string": old, "new_string": new},
                     json.dumps({"status": "ok", "filepath": f["new"], "occurrences": 1, "strategy": "exact",
                                 "diff": diff[:MAX_STDOUT], "is_truncated": len(diff) > MAX_STDOUT}))
            final[f["new"]] = content
        for rel, content in final.items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(content, encoding="utf-8")

        # 4. compile check
        py = [rel for rel in final if rel.endswith(".py")]
        if py:
            cmd = "python -m py_compile " + " ".join(shlex.quote(p) for p in py) + " && echo OK"
            out, err, rc = run(cmd, repo)
            if rc != 0:
                return None, "compile_failed"
            call(pick(T_VERIFY, iid), "run_command", {"command": cmd}, cmd_result(out, err, rc))

        # 5. git diff (real) + submit
        new_files = [f["new"] for f in files if f["old"] is None]
        if new_files:   # the harness diff includes new files; mark only OUR new files as intended
            run("git add -N -- " + " ".join(shlex.quote(p) for p in new_files), repo)
        diff_out, err, rc = run("git diff", repo)
        call(pick(T_DIFF, iid), "run_command", {"command": "git diff"}, cmd_result(diff_out, err, rc))
        call(pick(T_SUBMIT, iid), "submit_patch", {},
             json.dumps({"status": "ok", "patch_size": len(diff_out.encode()), "files_changed": len(final)}))

        # 6. VERIFY: our final files must equal the reference patch applied to a clean tree
        run("git reset -q && git checkout -- . && git clean -fdq", repo)
        ref = work / "ref.patch"
        ref_text = normalize_patch_text(task["patch"])
        ref.write_text(ref_text if ref_text.endswith("\n") else ref_text + "\n", encoding="utf-8")
        _, err, rc = run(f"git apply --whitespace=nowarn {shlex.quote(str(ref))}", repo)
        if rc != 0:
            return None, "reference_patch_does_not_apply"
        for rel, content in final.items():
            if (repo / rel).read_text(encoding="utf-8") != content:
                return None, "mismatch_vs_reference"

        targets = sorted({f"`{d[1]}`" for f in files if f["new"] in originals
                          for hk in f["hunks"] for s in split_clusters(hk)
                          for d in [enclosing_def(originals[f["new"]], first_change_line(s))] if d})
        where = ", ".join(f"`{f['new']}`" for f in files)
        summary = (f"Fixed the issue by updating {', '.join(targets)} in {where}." if targets
                   else f"Fixed the issue with a minimal change in {where}.")
        msgs.append({"role": "assistant", "content": summary})
        return {"instance_id": iid, "source": "synthetic", "messages": msgs, "tools": TOOLS}, None
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--snapshots-dir")
    ap.add_argument("--ids", help="JSON list of instance_ids to use (the TRAIN split)")
    ap.add_argument("--out", default="data/sft_synth.jsonl")
    ap.add_argument("--system-prompt", help="path to prompts/system.md (default: built-in v2 prompt)")
    ap.add_argument("--max-hunks", type=int, default=12)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    tasks = read_jsonl(a.tasks)
    if a.ids:
        keep = set(json.load(open(a.ids)))
        tasks = [t for t in tasks if t["instance_id"] in keep]
    if a.limit:
        tasks = tasks[: a.limit]
    system = load_system_prompt(a.system_prompt)
    rows, drops = [], Counter()
    for i, t in enumerate(tasks, 1):
        tgz = Path(a.snapshots_dir) / f"{t['instance_id']}.tgz"
        if not tgz.exists():
            drops["missing_snapshot"] += 1
            continue
        rec, why = synthesize(t, tgz, system, a.max_hunks)
        if rec:
            rows.append(rec)
        else:
            drops[why] += 1
        print(f"[{i}/{len(tasks)}] {t['instance_id']}: {'ok' if rec else 'DROP ' + why}", flush=True)
    write_jsonl(a.out, rows)
    print(f"\nwrote {len(rows)} trajectories to {a.out}; dropped {sum(drops.values())}: {dict(drops)}")


# ----------------------------------------------------------------- self-test
def selftest():
    """Build a tiny real git repo + snapshot + reference patch (two files, multiple hunks,
    a new file, a test-file hunk that must be excluded) and check the trajectory reproduces it."""
    tmp = Path(tempfile.mkdtemp(prefix="synth_selftest_"))
    try:
        repo = tmp / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        (repo / "pkg" / "__init__.py").write_text("")
        filler = "".join(f"def helper_{i}(x):\n    return x + {i}\n\n\n" for i in range(12))
        (repo / "pkg" / "stats.py").write_text(
            "def mean(xs):\n    return sum(xs) / len(xs)\n\n\n" + filler +
            "def median(xs):\n    ys = sorted(xs)\n    n = len(ys)\n    return ys[n // 2]\n\n\n"
            "def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    return x\n")
        (repo / "pkg" / "io.py").write_text("def load(path):\n    with open(path) as f:\n        return f.read()\n")
        (repo / "tests" / "test_stats.py").write_text("from pkg.stats import mean\n\ndef test_mean():\n    assert mean([2, 4]) == 3\n")
        sh = lambda c: subprocess.run(["bash", "-c", c], cwd=repo, check=True, capture_output=True, text=True).stdout
        sh("git init -q && git config user.email a@b.c && git config user.name t && git add -A && git commit -qm base")
        # reference fix: median even case, clamp upper bound, io encoding, new module, plus a test hunk
        s = (repo / "pkg" / "stats.py").read_text()
        s = s.replace("    return ys[n // 2]\n",
                      "    if n % 2:\n        return ys[n // 2]\n    return (ys[n // 2 - 1] + ys[n // 2]) / 2\n")
        s = s.replace("        return lo\n    return x\n", "        return lo\n    if x > hi:\n        return hi\n    return x\n")
        (repo / "pkg" / "stats.py").write_text(s)
        (repo / "pkg" / "io.py").write_text("def load(path):\n    with open(path, encoding=\"utf-8\") as f:\n        return f.read()\n")
        (repo / "pkg" / "constants.py").write_text("DEFAULT_ENCODING = \"utf-8\"\n")
        (repo / "tests" / "test_stats.py").write_text(
            "from pkg.stats import mean, median\n\ndef test_mean():\n    assert mean([2, 4]) == 3\n\ndef test_median():\n    assert median([1, 2, 3, 4]) == 2.5\n")
        sh("git add -N .")
        patch = sh("git diff")
        sh("git checkout -- . && git clean -fdq")
        snaps = tmp / "snapshots"
        snaps.mkdir()
        with tarfile.open(snaps / "demo_1.tgz", "w:gz") as t:
            t.add(repo, arcname="demo_1")
        task = {"instance_id": "demo_1", "repo": "demo/demo",
                "problem_statement": "median() returns the upper middle for even-length input; clamp() ignores hi; load() should read utf-8.",
                "hints_text": "", "patch": patch}
        rec, why = synthesize(task, snaps / "demo_1.tgz", load_system_prompt())
        assert rec is not None, f"synthesis failed: {why}"
        m = rec["messages"]
        roles = [x["role"] for x in m]
        assert roles[:2] == ["system", "user"] and roles[-1] == "assistant"
        names = [x["tool_calls"][0]["function"]["name"] for x in m if x.get("tool_calls")]
        assert names[0] == "run_command" and names[-1] == "submit_patch", names
        assert names.count("edit_file") == 3, names                 # median, clamp, io -- not the test file
        assert names.count("write_file") == 1, names                 # constants.py
        edited = [json.loads(x["tool_calls"][0]["function"]["arguments"]) for x in m
                  if x.get("tool_calls") and x["tool_calls"][0]["function"]["name"] in ("edit_file", "write_file")]
        assert all("tests/" not in e["filepath"] for e in edited), "test file must be excluded"
        for i, x in enumerate(m):                                    # every tool msg follows its call
            if x["role"] == "tool":
                assert m[i - 1]["tool_calls"][0]["id"] == x["tool_call_id"]
        grep = json.loads(m[3]["content"])
        assert grep["status"] == "ok" and "stats.py" in grep["stdout"], grep    # real git grep output
        assert "Workspace Layout" in m[1]["content"] and "./pkg" in m[1]["content"]
        first_cmd = json.loads(m[2]["tool_calls"][0]["function"]["arguments"])["command"]
        assert "def median" in first_cmd and "helper_" not in first_cmd, first_cmd
        diff_msg = next(json.loads(m[i + 1]["content"]) for i, x in enumerate(m) if x.get("tool_calls")
                        and '"git diff"' in x["tool_calls"][0]["function"]["arguments"])
        assert ".pyc" not in diff_msg["stdout"] and "constants.py" in diff_msg["stdout"], diff_msg["stdout"][:300]
        assert "tests/" not in diff_msg["stdout"]
        for fn in ("median", "clamp", "load"):
            assert fn in m[-1]["content"], m[-1]["content"]
        # a broken reference patch must be dropped, not emitted
        bad = dict(task, patch=patch.replace("-    with open(path) as f:", "-    with open(path) as fh:"))
        rec2, why2 = synthesize(bad, snaps / "demo_1.tgz", load_system_prompt())
        assert rec2 is None, "a patch that does not match the snapshot must be dropped"
        if os.environ.get("SHOW"):
            for x in m[1:]:
                body = x.get("content") or ""
                tc = x.get("tool_calls")
                print(f"--- {x['role']}: {body[:300]}")
                if tc:
                    print("    CALL", tc[0]["function"]["name"], tc[0]["function"]["arguments"][:200])
        print("edit old_strings (minimal, unique):")
        for e in edited:
            if "old_string" in e:
                print("   ", repr(e["old_string"])[:90])
        print(f"tool calls: {names}")
        print(f"corrupted patch -> {'DROPPED (' + str(why2) + ')' if rec2 is None else 'kept'}")
        if os.environ.get("DUMP"):
            write_jsonl(os.environ["DUMP"], [rec])
        print(f"SELFTEST OK - {len(m)} messages, {len(names)} tool calls, reproduces reference patch")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
