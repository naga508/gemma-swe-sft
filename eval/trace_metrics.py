#!/usr/bin/env python3
"""Behaviour metrics for agent runs, computed from the proxy's trace log.

The serving proxy (eval/react/serve_cell.py) writes one JSON line per model call:
  {"t": ..., "task": <instance id>, "request": {"messages": [...], "tools": [...]},
   "status": 200, "response": <JSON body, or the raw SSE stream when streaming>}
Each request carries the conversation so far (OpenAI chat format), so the agent's
trajectory can be rebuilt from the log alone, independent of harness internals. Harness
compaction can drop early turns from later requests, so turns are collected across ALL
requests of a task and de-duplicated, not read from the last request only.

Per task:
  tool_calls            number of distinct tool calls
  repeat_rate           share of calls identical (same tool, same arguments) to an earlier call
  max_repeat_streak     longest run of consecutive calls that repeat an earlier call
  first_edit_call       1-based index of the first edit (edit_file / write_file / sed -i ...), or None
  failed_edit_rate      share of edit_file calls whose result reports an error or no match
  thought_rate          share of tool-call turns with written text before the call
  thought_repeat_rate   share of written thoughts identical to an earlier one (templated, ReAct-IM-like)

Usage:
  python eval/trace_metrics.py traces_26b_react.jsonl [--ab ab_26b_react.json] [--out metrics.json]
  python eval/trace_metrics.py --compare ab_26b_base.json ab_26b_react.json   # paired A/B
  python eval/trace_metrics.py --selftest
"""
import argparse
import json
import math
import re
import sys
from collections import OrderedDict

EDIT_TOOLS = {"edit_file", "write_file"}
SHELL_EDIT = re.compile(r"\bsed\s+-i\b|\bperl\s+-pi\b|<<\s*['\"]?\w+['\"]?|\bcat\s*>|\btee\b|open\([^)]*['\"]w")
EDIT_FAIL = re.compile(r"no match|not found|did not match|0 occurrences|multiple (matches|occurrences)|"
                       r"\berror\b|failed|does not exist", re.I)
SKIP_TASKS = {None, "", "smoke_test"}


# ---------------------------------------------------------------- parsing
def parse_response(text):
    """Return the assistant message {content, tool_calls} from a JSON body or an SSE stream."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("{"):
        try:
            body = json.loads(text)
            return (body.get("choices") or [{}])[0].get("message")
        except json.JSONDecodeError:
            return None
    content, calls = [], {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = (json.loads(data).get("choices") or [{}])[0].get("delta") or {}
        except json.JSONDecodeError:
            continue
        if delta.get("content"):
            content.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                         "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            slot["function"]["name"] += fn.get("name") or ""
            slot["function"]["arguments"] += fn.get("arguments") or ""
    msg = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return msg


def load_traces(path):
    """task id -> list of records in time order."""
    by_task = OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("task") in SKIP_TASKS:
                continue
            by_task.setdefault(rec["task"], []).append(rec)
    for recs in by_task.values():
        recs.sort(key=lambda r: r.get("t", 0))
    return by_task


def _turn_key(msg):
    ids = tuple(tc.get("id") or "" for tc in msg.get("tool_calls") or [])
    if ids and all(ids):
        return ("ids",) + ids
    calls = tuple((tc["function"]["name"], tc["function"].get("arguments", ""))
                  for tc in msg.get("tool_calls") or [])
    return ("text", (msg.get("content") or "").strip(), calls)


def rebuild(records):
    """Rebuild one task's trajectory: (head, turns, results, tools).
    head    = [system, first user] from the earliest request
    turns   = assistant messages in order, de-duplicated across requests
    results = tool_call_id -> tool result text
    tools   = tool schemas from the requests"""
    head, turns, seen, results, tools = [], [], set(), {}, None
    for rec in records:
        req = rec.get("request") or {}
        msgs = req.get("messages") or []
        tools = tools or req.get("tools")
        if not head:
            head = [m for m in msgs[:2] if m.get("role") in ("system", "user")]
        candidates = [m for m in msgs if m.get("role") == "assistant"]
        resp = parse_response(rec.get("response")) if rec.get("status", 200) == 200 else None
        if resp and (resp.get("content") or resp.get("tool_calls")):
            candidates.append(resp)
        for m in candidates:
            k = _turn_key(m)
            if k not in seen:
                seen.add(k)
                turns.append({"role": "assistant", "content": m.get("content"),
                              **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})})
        for m in msgs:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                c = m.get("content")
                results[m["tool_call_id"]] = c if isinstance(c, str) else json.dumps(c)
    return head, turns, results, tools


# ---------------------------------------------------------------- metrics
def _norm_args(raw):
    try:
        obj = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except json.JSONDecodeError:
        return re.sub(r"\s+", " ", str(raw)).strip()
    if isinstance(obj, dict):
        obj = {k: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v for k, v in obj.items()}
    return json.dumps(obj, sort_keys=True)


def _is_edit(name, args):
    if name in EDIT_TOOLS:
        return True
    if name == "run_command":
        try:
            cmd = json.loads(args).get("command", "") if isinstance(args, str) else ""
        except (json.JSONDecodeError, AttributeError):
            cmd = str(args)
        return bool(SHELL_EDIT.search(cmd)) and "git diff" not in cmd
    return False


def task_metrics(records):
    _, turns, results, _ = rebuild(records)
    calls, thoughts = [], []
    for t in turns:
        tcs = t.get("tool_calls") or []
        if not tcs:
            continue
        text = (t.get("content") or "").strip()
        thoughts.append(text)
        for tc in tcs:
            fn = tc.get("function") or {}
            calls.append((fn.get("name", ""), fn.get("arguments", ""), tc.get("id")))
    seen, repeats, streak, best = set(), 0, 0, 0
    first_edit, edits, failed = None, 0, 0
    for i, (name, args, cid) in enumerate(calls, 1):
        key = (name, _norm_args(args))
        if key in seen:
            repeats += 1
            streak += 1
            best = max(best, streak)
        else:
            seen.add(key)
            streak = 0
        if first_edit is None and _is_edit(name, args):
            first_edit = i
        if name == "edit_file":
            edits += 1
            if cid and EDIT_FAIL.search(results.get(cid, "") or ""):
                failed += 1
    written = [re.sub(r"\[call \d+/\d+\]", "", th).strip().lower() for th in thoughts if th]
    thought_repeats = len(written) - len(set(written))
    n = len(calls)
    return {
        "tool_calls": n,
        "repeat_rate": round(repeats / n, 3) if n else 0.0,
        "max_repeat_streak": best,
        "first_edit_call": first_edit,
        "failed_edit_rate": round(failed / edits, 3) if edits else None,
        "thought_rate": round(sum(1 for th in thoughts if th) / len(thoughts), 3) if thoughts else 0.0,
        "thought_repeat_rate": round(thought_repeats / len(written), 3) if written else None,
    }


def summarize(per_task):
    def mean(key):
        vals = [m[key] for m in per_task.values() if m.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    n = len(per_task)
    return {
        "tasks": n,
        "mean_tool_calls": mean("tool_calls"),
        "mean_repeat_rate": mean("repeat_rate"),
        "tasks_with_repeat_streak_3plus": sum(1 for m in per_task.values() if m["max_repeat_streak"] >= 3),
        "tasks_never_edited": sum(1 for m in per_task.values() if m["first_edit_call"] is None),
        "mean_first_edit_call": mean("first_edit_call"),
        "mean_failed_edit_rate": mean("failed_edit_rate"),
        "mean_thought_rate": mean("thought_rate"),
        "mean_thought_repeat_rate": mean("thought_repeat_rate"),
    }


# ---------------------------------------------------------------- paired A/B
def sign_test(wins_a, wins_b):
    """Two-sided exact sign test on discordant pairs."""
    n, k = wins_a + wins_b, min(wins_a, wins_b)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * p), 4)


def compare(ab_a, ab_b):
    a = {r["id"]: r for r in ab_a["tasks"]}
    b = {r["id"]: r for r in ab_b["tasks"]}
    ids = sorted(set(a) & set(b))
    out = {"arms": [ab_a.get("arm"), ab_b.get("arm")], "paired_tasks": len(ids)}
    for name, fn in (("resolved", lambda r: bool(r.get("resolved"))),
                     ("produced_patch", lambda r: r.get("patch_chars", 0) > 0)):
        only_a = sum(1 for i in ids if fn(a[i]) and not fn(b[i]))
        only_b = sum(1 for i in ids if fn(b[i]) and not fn(a[i]))
        out[name] = {out["arms"][0]: sum(fn(a[i]) for i in ids), out["arms"][1]: sum(fn(b[i]) for i in ids),
                     "only_" + str(out["arms"][0]): only_a, "only_" + str(out["arms"][1]): only_b,
                     "sign_test_p": sign_test(only_a, only_b)}
    if "behaviour" in ab_a and "behaviour" in ab_b:
        out["behaviour"] = {k: [ab_a["behaviour"].get(k), ab_b["behaviour"].get(k)]
                            for k in ab_a["behaviour"]}
    return out


def run(trace_path, ab_path=None):
    per_task = {task: task_metrics(recs) for task, recs in load_traces(trace_path).items()}
    result = {"summary": summarize(per_task), "per_task": per_task}
    if ab_path:
        ab = json.load(open(ab_path))
        res = {r["id"]: r for r in ab["tasks"]}
        for task, m in per_task.items():
            if task in res:
                m["resolved"] = bool(res[task].get("resolved"))
                m["patch_chars"] = res[task].get("patch_chars", 0)
    return result


# ---------------------------------------------------------------- self-test
def _fake_trace():
    """Two tasks: one looping without thoughts (streamed), one ReAct-style with compaction."""
    def tc(i, name, args):
        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    recs, t = [], 0.0
    sysm, user = {"role": "system", "content": "sys"}, {"role": "user", "content": "fix bug"}
    # task A: same grep three times, no thoughts, no edit; responses streamed (SSE)
    hist = [sysm, user]
    for i in range(4):
        call = tc(i, "run_command", {"command": "git grep -nF  foo"})
        sse = "\n".join([
            'data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"c{i}", "function": {"name": "run_command", "arguments": ""}}]}}]}),
            'data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": call["function"]["arguments"]}}]}}]}),
            "data: [DONE]"])
        t += 1
        recs.append({"t": t, "task": "A", "status": 200, "request": {"messages": list(hist)}, "response": sse})
        hist += [{"role": "assistant", "content": None, "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": "nothing"}]
    # task B: thoughts, a failed edit, then a good edit; the last request lost early turns (compaction)
    steps = [("Thought: [call 1/28] Progress: issue names parse | Next: find it", "run_command", {"command": "git grep -nF 'def parse'"}, "a.py:3"),
             ("Thought: [call 2/28] Progress: a.py:3 | Next: edit", "edit_file", {"filepath": "a.py", "old_string": "x", "new_string": "y"}, "Error: no match for old_string"),
             ("Thought: [call 3/28] Progress: no match | Next: read lines", "read_file", {"filepath": "a.py"}, "def parse(): ..."),
             ("Thought: [call 4/28] Progress: found exact text | Next: edit again", "edit_file", {"filepath": "a.py", "old_string": "int(", "new_string": "float("}, "ok")]
    hist = [sysm, user]
    for i, (th, name, args, res) in enumerate(steps, 10):
        msg = {"role": "assistant", "content": th, "tool_calls": [tc(i, name, args)]}
        req_msgs = [sysm, user] + hist[-2:] if i == 13 else list(hist)   # compaction on the last call
        t += 1
        recs.append({"t": t, "task": "B", "status": 200, "request": {"messages": req_msgs, "tools": [{"x": 1}]},
                     "response": json.dumps({"choices": [{"message": msg}]})})
        hist += [msg, {"role": "tool", "tool_call_id": f"c{i}", "content": res}]
    recs.append({"t": 0, "task": "smoke_test", "request": {"messages": []}, "response": "{}"})
    return recs


def selftest():
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "traces.jsonl")
        with open(path, "w") as f:
            for r in _fake_trace():
                f.write(json.dumps(r) + "\n")
        res = run(path)
        a, b = res["per_task"]["A"], res["per_task"]["B"]
        assert set(res["per_task"]) == {"A", "B"}, res["per_task"].keys()
        assert a["tool_calls"] == 4 and a["repeat_rate"] == 0.75 and a["max_repeat_streak"] == 3, a
        assert a["first_edit_call"] is None and a["thought_rate"] == 0.0, a
        assert b["tool_calls"] == 4 and b["repeat_rate"] == 0.0, b        # compaction did not lose turns
        assert b["first_edit_call"] == 2 and b["failed_edit_rate"] == 0.5, b
        assert b["thought_rate"] == 1.0 and b["thought_repeat_rate"] == 0.0, b
        s = res["summary"]
        assert s["tasks_never_edited"] == 1 and s["tasks_with_repeat_streak_3plus"] == 1, s
    assert sign_test(10, 1) == 0.0117, sign_test(10, 1)       # matches the E2B A/B (p ~ 0.012)
    assert sign_test(0, 0) == 1.0
    ab_a = {"arm": "base", "tasks": [{"id": "x", "resolved": True, "patch_chars": 5}, {"id": "y", "resolved": False, "patch_chars": 0}]}
    ab_b = {"arm": "react", "tasks": [{"id": "x", "resolved": True, "patch_chars": 5}, {"id": "y", "resolved": True, "patch_chars": 9}]}
    c = compare(ab_a, ab_b)
    assert c["resolved"]["only_react"] == 1 and c["produced_patch"]["only_base"] == 0, c
    print("trace_metrics selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="?")
    ap.add_argument("--ab", help="ab_<arm>.json from the evaluation cell, to attach resolved/patch per task")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("AB_A", "AB_B"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.compare:
        res = compare(json.load(open(a.compare[0])), json.load(open(a.compare[1])))
    elif a.traces:
        res = run(a.traces, a.ab)
    else:
        ap.error("give a trace file, --compare or --selftest")
    text = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    print(text if not a.traces or a.compare else json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
