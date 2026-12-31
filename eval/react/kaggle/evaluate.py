# Auto-generated from gemma_26b_react_ab.ipynb by build_kaggle_runfiles.py. Do not edit by hand.
# Exec'd from a Kaggle cell with: exec(open(this_file).read(), globals())

# eval/trace_metrics.py from the repo, written to disk and imported
open('/kaggle/working/trace_metrics.py', 'w').write('#!/usr/bin/env python3\n"""Behaviour metrics for agent runs, computed from the proxy\'s trace log.\n\nThe serving proxy (eval/react/serve_cell.py) writes one JSON line per model call:\n  {"t": ..., "task": <instance id>, "request": {"messages": [...], "tools": [...]},\n   "status": 200, "response": <JSON body, or the raw SSE stream when streaming>}\nEach request carries the conversation so far (OpenAI chat format), so the agent\'s\ntrajectory can be rebuilt from the log alone, independent of harness internals. Harness\ncompaction can drop early turns from later requests, so turns are collected across ALL\nrequests of a task and de-duplicated, not read from the last request only.\n\nPer task:\n  tool_calls            number of distinct tool calls\n  repeat_rate           share of calls identical (same tool, same arguments) to an earlier call\n  max_repeat_streak     longest run of consecutive calls that repeat an earlier call\n  first_edit_call       1-based index of the first edit (edit_file / write_file / sed -i ...), or None\n  failed_edit_rate      share of edit_file calls whose result reports an error or no match\n  thought_rate          share of tool-call turns with written text before the call\n  thought_repeat_rate   share of written thoughts identical to an earlier one (templated, ReAct-IM-like)\n\nUsage:\n  python eval/trace_metrics.py traces_26b_react.jsonl [--ab ab_26b_react.json] [--out metrics.json]\n  python eval/trace_metrics.py --compare ab_26b_base.json ab_26b_react.json   # paired A/B\n  python eval/trace_metrics.py --selftest\n"""\nimport argparse\nimport json\nimport math\nimport re\nimport sys\nfrom collections import OrderedDict\n\nEDIT_TOOLS = {"edit_file", "write_file"}\nSHELL_EDIT = re.compile(r"\\bsed\\s+-i\\b|\\bperl\\s+-pi\\b|<<\\s*[\'\\"]?\\w+[\'\\"]?|\\bcat\\s*>|\\btee\\b|open\\([^)]*[\'\\"]w")\nEDIT_FAIL = re.compile(r"no match|not found|did not match|0 occurrences|multiple (matches|occurrences)|"\n                       r"\\berror\\b|failed|does not exist", re.I)\nSKIP_TASKS = {None, "", "smoke_test"}\n\n\n# ---------------------------------------------------------------- parsing\ndef parse_response(text):\n    """Return the assistant message {content, tool_calls} from a JSON body or an SSE stream."""\n    if not text:\n        return None\n    text = text.strip()\n    if text.startswith("{"):\n        try:\n            body = json.loads(text)\n            return (body.get("choices") or [{}])[0].get("message")\n        except json.JSONDecodeError:\n            return None\n    content, calls = [], {}\n    for line in text.splitlines():\n        line = line.strip()\n        if not line.startswith("data:"):\n            continue\n        data = line[5:].strip()\n        if data == "[DONE]":\n            break\n        try:\n            delta = (json.loads(data).get("choices") or [{}])[0].get("delta") or {}\n        except json.JSONDecodeError:\n            continue\n        if delta.get("content"):\n            content.append(delta["content"])\n        for tc in delta.get("tool_calls") or []:\n            slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",\n                                                         "function": {"name": "", "arguments": ""}})\n            if tc.get("id"):\n                slot["id"] = tc["id"]\n            fn = tc.get("function") or {}\n            slot["function"]["name"] += fn.get("name") or ""\n            slot["function"]["arguments"] += fn.get("arguments") or ""\n    msg = {"role": "assistant", "content": "".join(content) or None}\n    if calls:\n        msg["tool_calls"] = [calls[i] for i in sorted(calls)]\n    return msg\n\n\ndef load_traces(path):\n    """task id -> list of records in time order."""\n    by_task = OrderedDict()\n    with open(path, encoding="utf-8") as f:\n        for line in f:\n            line = line.strip()\n            if not line:\n                continue\n            try:\n                rec = json.loads(line)\n            except json.JSONDecodeError:\n                continue\n            if rec.get("task") in SKIP_TASKS:\n                continue\n            by_task.setdefault(rec["task"], []).append(rec)\n    for recs in by_task.values():\n        recs.sort(key=lambda r: r.get("t", 0))\n    return by_task\n\n\ndef _turn_key(msg):\n    ids = tuple(tc.get("id") or "" for tc in msg.get("tool_calls") or [])\n    if ids and all(ids):\n        return ("ids",) + ids\n    calls = tuple((tc["function"]["name"], tc["function"].get("arguments", ""))\n                  for tc in msg.get("tool_calls") or [])\n    return ("text", (msg.get("content") or "").strip(), calls)\n\n\ndef rebuild(records):\n    """Rebuild one task\'s trajectory: (head, turns, results, tools).\n    head    = [system, first user] from the earliest request\n    turns   = assistant messages in order, de-duplicated across requests\n    results = tool_call_id -> tool result text\n    tools   = tool schemas from the requests"""\n    head, turns, seen, results, tools = [], [], set(), {}, None\n    for rec in records:\n        req = rec.get("request") or {}\n        msgs = req.get("messages") or []\n        tools = tools or req.get("tools")\n        if not head:\n            head = [m for m in msgs[:2] if m.get("role") in ("system", "user")]\n        candidates = [m for m in msgs if m.get("role") == "assistant"]\n        resp = parse_response(rec.get("response")) if rec.get("status", 200) == 200 else None\n        if resp and (resp.get("content") or resp.get("tool_calls")):\n            candidates.append(resp)\n        for m in candidates:\n            k = _turn_key(m)\n            if k not in seen:\n                seen.add(k)\n                turns.append({"role": "assistant", "content": m.get("content"),\n                              **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})})\n        for m in msgs:\n            if m.get("role") == "tool" and m.get("tool_call_id"):\n                c = m.get("content")\n                results[m["tool_call_id"]] = c if isinstance(c, str) else json.dumps(c)\n    return head, turns, results, tools\n\n\n# ---------------------------------------------------------------- metrics\ndef _norm_args(raw):\n    try:\n        obj = json.loads(raw) if isinstance(raw, str) else (raw or {})\n    except json.JSONDecodeError:\n        return re.sub(r"\\s+", " ", str(raw)).strip()\n    if isinstance(obj, dict):\n        obj = {k: re.sub(r"\\s+", " ", v).strip() if isinstance(v, str) else v for k, v in obj.items()}\n    return json.dumps(obj, sort_keys=True)\n\n\ndef _is_edit(name, args):\n    if name in EDIT_TOOLS:\n        return True\n    if name == "run_command":\n        try:\n            cmd = json.loads(args).get("command", "") if isinstance(args, str) else ""\n        except (json.JSONDecodeError, AttributeError):\n            cmd = str(args)\n        return bool(SHELL_EDIT.search(cmd)) and "git diff" not in cmd\n    return False\n\n\ndef task_metrics(records):\n    _, turns, results, _ = rebuild(records)\n    calls, thoughts = [], []\n    for t in turns:\n        tcs = t.get("tool_calls") or []\n        if not tcs:\n            continue\n        text = (t.get("content") or "").strip()\n        thoughts.append(text)\n        for tc in tcs:\n            fn = tc.get("function") or {}\n            calls.append((fn.get("name", ""), fn.get("arguments", ""), tc.get("id")))\n    seen, repeats, streak, best = set(), 0, 0, 0\n    first_edit, edits, failed = None, 0, 0\n    for i, (name, args, cid) in enumerate(calls, 1):\n        key = (name, _norm_args(args))\n        if key in seen:\n            repeats += 1\n            streak += 1\n            best = max(best, streak)\n        else:\n            seen.add(key)\n            streak = 0\n        if first_edit is None and _is_edit(name, args):\n            first_edit = i\n        if name == "edit_file":\n            edits += 1\n            if cid and EDIT_FAIL.search(results.get(cid, "") or ""):\n                failed += 1\n    written = [re.sub(r"\\[call \\d+/\\d+\\]", "", th).strip().lower() for th in thoughts if th]\n    thought_repeats = len(written) - len(set(written))\n    n = len(calls)\n    return {\n        "tool_calls": n,\n        "repeat_rate": round(repeats / n, 3) if n else 0.0,\n        "max_repeat_streak": best,\n        "first_edit_call": first_edit,\n        "failed_edit_rate": round(failed / edits, 3) if edits else None,\n        "thought_rate": round(sum(1 for th in thoughts if th) / len(thoughts), 3) if thoughts else 0.0,\n        "thought_repeat_rate": round(thought_repeats / len(written), 3) if written else None,\n    }\n\n\ndef summarize(per_task):\n    def mean(key):\n        vals = [m[key] for m in per_task.values() if m.get(key) is not None]\n        return round(sum(vals) / len(vals), 3) if vals else None\n    n = len(per_task)\n    return {\n        "tasks": n,\n        "mean_tool_calls": mean("tool_calls"),\n        "mean_repeat_rate": mean("repeat_rate"),\n        "tasks_with_repeat_streak_3plus": sum(1 for m in per_task.values() if m["max_repeat_streak"] >= 3),\n        "tasks_never_edited": sum(1 for m in per_task.values() if m["first_edit_call"] is None),\n        "mean_first_edit_call": mean("first_edit_call"),\n        "mean_failed_edit_rate": mean("failed_edit_rate"),\n        "mean_thought_rate": mean("thought_rate"),\n        "mean_thought_repeat_rate": mean("thought_repeat_rate"),\n    }\n\n\n# ---------------------------------------------------------------- paired A/B\ndef sign_test(wins_a, wins_b):\n    """Two-sided exact sign test on discordant pairs."""\n    n, k = wins_a + wins_b, min(wins_a, wins_b)\n    if n == 0:\n        return 1.0\n    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n\n    return round(min(1.0, 2 * p), 4)\n\n\ndef compare(ab_a, ab_b):\n    a = {r["id"]: r for r in ab_a["tasks"]}\n    b = {r["id"]: r for r in ab_b["tasks"]}\n    ids = sorted(set(a) & set(b))\n    out = {"arms": [ab_a.get("arm"), ab_b.get("arm")], "paired_tasks": len(ids)}\n    for name, fn in (("resolved", lambda r: bool(r.get("resolved"))),\n                     ("produced_patch", lambda r: r.get("patch_chars", 0) > 0)):\n        only_a = sum(1 for i in ids if fn(a[i]) and not fn(b[i]))\n        only_b = sum(1 for i in ids if fn(b[i]) and not fn(a[i]))\n        out[name] = {out["arms"][0]: sum(fn(a[i]) for i in ids), out["arms"][1]: sum(fn(b[i]) for i in ids),\n                     "only_" + str(out["arms"][0]): only_a, "only_" + str(out["arms"][1]): only_b,\n                     "sign_test_p": sign_test(only_a, only_b)}\n    if "behaviour" in ab_a and "behaviour" in ab_b:\n        out["behaviour"] = {k: [ab_a["behaviour"].get(k), ab_b["behaviour"].get(k)]\n                            for k in ab_a["behaviour"]}\n    return out\n\n\ndef run(trace_path, ab_path=None):\n    per_task = {task: task_metrics(recs) for task, recs in load_traces(trace_path).items()}\n    result = {"summary": summarize(per_task), "per_task": per_task}\n    if ab_path:\n        ab = json.load(open(ab_path))\n        res = {r["id"]: r for r in ab["tasks"]}\n        for task, m in per_task.items():\n            if task in res:\n                m["resolved"] = bool(res[task].get("resolved"))\n                m["patch_chars"] = res[task].get("patch_chars", 0)\n    return result\n\n\n# ---------------------------------------------------------------- self-test\ndef _fake_trace():\n    """Two tasks: one looping without thoughts (streamed), one ReAct-style with compaction."""\n    def tc(i, name, args):\n        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}\n    recs, t = [], 0.0\n    sysm, user = {"role": "system", "content": "sys"}, {"role": "user", "content": "fix bug"}\n    # task A: same grep three times, no thoughts, no edit; responses streamed (SSE)\n    hist = [sysm, user]\n    for i in range(4):\n        call = tc(i, "run_command", {"command": "git grep -nF  foo"})\n        sse = "\\n".join([\n            \'data: \' + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"c{i}", "function": {"name": "run_command", "arguments": ""}}]}}]}),\n            \'data: \' + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": call["function"]["arguments"]}}]}}]}),\n            "data: [DONE]"])\n        t += 1\n        recs.append({"t": t, "task": "A", "status": 200, "request": {"messages": list(hist)}, "response": sse})\n        hist += [{"role": "assistant", "content": None, "tool_calls": [call]},\n                 {"role": "tool", "tool_call_id": f"c{i}", "content": "nothing"}]\n    # task B: thoughts, a failed edit, then a good edit; the last request lost early turns (compaction)\n    steps = [("Thought: [call 1/28] Progress: issue names parse | Next: find it", "run_command", {"command": "git grep -nF \'def parse\'"}, "a.py:3"),\n             ("Thought: [call 2/28] Progress: a.py:3 | Next: edit", "edit_file", {"filepath": "a.py", "old_string": "x", "new_string": "y"}, "Error: no match for old_string"),\n             ("Thought: [call 3/28] Progress: no match | Next: read lines", "read_file", {"filepath": "a.py"}, "def parse(): ..."),\n             ("Thought: [call 4/28] Progress: found exact text | Next: edit again", "edit_file", {"filepath": "a.py", "old_string": "int(", "new_string": "float("}, "ok")]\n    hist = [sysm, user]\n    for i, (th, name, args, res) in enumerate(steps, 10):\n        msg = {"role": "assistant", "content": th, "tool_calls": [tc(i, name, args)]}\n        req_msgs = [sysm, user] + hist[-2:] if i == 13 else list(hist)   # compaction on the last call\n        t += 1\n        recs.append({"t": t, "task": "B", "status": 200, "request": {"messages": req_msgs, "tools": [{"x": 1}]},\n                     "response": json.dumps({"choices": [{"message": msg}]})})\n        hist += [msg, {"role": "tool", "tool_call_id": f"c{i}", "content": res}]\n    recs.append({"t": 0, "task": "smoke_test", "request": {"messages": []}, "response": "{}"})\n    return recs\n\n\ndef selftest():\n    import os\n    import tempfile\n    with tempfile.TemporaryDirectory() as d:\n        path = os.path.join(d, "traces.jsonl")\n        with open(path, "w") as f:\n            for r in _fake_trace():\n                f.write(json.dumps(r) + "\\n")\n        res = run(path)\n        a, b = res["per_task"]["A"], res["per_task"]["B"]\n        assert set(res["per_task"]) == {"A", "B"}, res["per_task"].keys()\n        assert a["tool_calls"] == 4 and a["repeat_rate"] == 0.75 and a["max_repeat_streak"] == 3, a\n        assert a["first_edit_call"] is None and a["thought_rate"] == 0.0, a\n        assert b["tool_calls"] == 4 and b["repeat_rate"] == 0.0, b        # compaction did not lose turns\n        assert b["first_edit_call"] == 2 and b["failed_edit_rate"] == 0.5, b\n        assert b["thought_rate"] == 1.0 and b["thought_repeat_rate"] == 0.0, b\n        s = res["summary"]\n        assert s["tasks_never_edited"] == 1 and s["tasks_with_repeat_streak_3plus"] == 1, s\n    assert sign_test(10, 1) == 0.0117, sign_test(10, 1)       # matches the E2B A/B (p ~ 0.012)\n    assert sign_test(0, 0) == 1.0\n    ab_a = {"arm": "base", "tasks": [{"id": "x", "resolved": True, "patch_chars": 5}, {"id": "y", "resolved": False, "patch_chars": 0}]}\n    ab_b = {"arm": "react", "tasks": [{"id": "x", "resolved": True, "patch_chars": 5}, {"id": "y", "resolved": True, "patch_chars": 9}]}\n    c = compare(ab_a, ab_b)\n    assert c["resolved"]["only_react"] == 1 and c["produced_patch"]["only_base"] == 0, c\n    print("trace_metrics selftest OK")\n\n\ndef main():\n    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)\n    ap.add_argument("traces", nargs="?")\n    ap.add_argument("--ab", help="ab_<arm>.json from the evaluation cell, to attach resolved/patch per task")\n    ap.add_argument("--out")\n    ap.add_argument("--compare", nargs=2, metavar=("AB_A", "AB_B"))\n    ap.add_argument("--selftest", action="store_true")\n    a = ap.parse_args()\n    if a.selftest:\n        return selftest()\n    if a.compare:\n        res = compare(json.load(open(a.compare[0])), json.load(open(a.compare[1])))\n    elif a.traces:\n        res = run(a.traces, a.ab)\n    else:\n        ap.error("give a trace file, --compare or --selftest")\n    text = json.dumps(res, indent=1)\n    if a.out:\n        open(a.out, "w").write(text)\n    print(text if not a.traces or a.compare else json.dumps(res["summary"], indent=1))\n\n\nif __name__ == "__main__":\n    sys.exit(main())\n')
import sys
sys.path.insert(0, '/kaggle/working')
from trace_metrics import run as run_metrics, compare as compare_arms


import asyncio
import concurrent.futures
import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator


def run_sync(coro_or_fn, *args, **kwargs):
    """Run an async coroutine synchronously inside a notebook event loop."""
    if callable(coro_or_fn) and not asyncio.iscoroutine(coro_or_fn):
        fn = lambda: coro_or_fn(*args, **kwargs)
    else:
        fn = lambda: coro_or_fn
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(fn())).result()
    return asyncio.run(fn())


# Read optional evaluation settings from the submission's eval_config.yaml / eval_config.yml
eval_config_file = next(
    (c for name in ('eval_config.yaml', 'eval_config.yml') if (c := AGENT_DIR / name).is_file()),
    None,
)
raw_eval_cfg = (
    yaml.safe_load(eval_config_file.read_text(encoding='utf-8')) or {}
    if eval_config_file is not None
    else {}
)
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 300))
verification_timeout_seconds = int(eval_section.get('verification_timeout_seconds', 300))
max_tool_calls = int(eval_section.get('max_tool_calls', 100))
max_time_minutes = float(eval_section.get('max_time_minutes', 60.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else None
if SLOW_HW:
    # T4: wall-clock limit chosen by the serving cell (15 min in fp16, 30 min in fp32),
    # identical in both arms, so the 28-tool-call budget is what normally bounds the agent
    max_time_minutes = TASK_MINUTES

# Select a small subset of tasks from the published dataset
SAMPLE_TASKS = [t for t in tasks if t.instance_id in VAL_IDS]   # held-out val split only
if globals().get('MAX_TASKS'):
    SAMPLE_TASKS = SAMPLE_TASKS[:MAX_TASKS]   # quick timing/smoke subset
    print(f'MAX_TASKS set -> running only {len(SAMPLE_TASKS)} task(s)')
print(f'{ARM}: {len(SAMPLE_TASKS)} val tasks | budget: {max_time_minutes} min, {max_tool_calls} calls, {timeout_seconds}s/command')
limits, gen_constraints = build_submission_limits()

# graph_dir / embeddings_dir: optional code-graph + embedding retrieval inputs shipped
# with the competition data. The original notebook passes sibling subdirs of DATA_DIR;
# their exact names vary by data version, so discover them, falling back to None. Our agent
# prompt tells the model to use `git grep` rather than semantic search, so None is harmless.
def _discover_dir(base, *needles):
    try:
        for p in sorted(base.iterdir()):
            if p.is_dir() and any(n in p.name.lower() for n in needles):
                return p
    except (FileNotFoundError, NotADirectoryError):
        pass
    return None
GRAPH_DIR = globals().get('GRAPH_DIR') or _discover_dir(DATA_DIR, 'graph')
EMBEDDINGS_DIR = globals().get('EMBEDDINGS_DIR') or _discover_dir(DATA_DIR, 'embed')
print('DATA_DIR children:', [p.name for p in sorted(DATA_DIR.iterdir())] if DATA_DIR.exists() else '(missing)')
print(f'graph_dir -> {GRAPH_DIR} | embeddings_dir -> {EMBEDDINGS_DIR}')

# Configure Evaluator to run Phase 1 (agent patch generation) and Phase 2 (verification)
# using the subprocess sandbox backend and the submission's eval_config parameters
_eval_kwargs = dict(
    tasks_path=TASKS_PATH,
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=WORKING_DIR / 'results',
    submission_dir=AGENT_DIR,
    models=models,
    sandbox='subprocess',
    timeout_seconds=timeout_seconds,
    verification_timeout_seconds=verification_timeout_seconds,
    max_time_minutes=max_time_minutes,
    max_tool_calls=max_tool_calls,
    max_turns=max_turns,
    limits=limits,
    generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    # plain dict: accepted by every google-adk version (the class moved between releases)
    events_compaction_config={
        'compaction_interval': 15,
        'overlap_size': 2,
        'token_threshold': 14336,
        'event_retention_size': 5,
    },
    wheels_dir=DATA_DIR / 'wheels',
    verbose=False,
)
# include the optional retrieval dirs only when discovered; let EvalConfig default them otherwise
for _k, _v in (('graph_dir', GRAPH_DIR), ('embeddings_dir', EMBEDDINGS_DIR)):
    if _v is not None:
        _eval_kwargs[_k] = _v
try:
    eval_config = EvalConfig(**_eval_kwargs)
except TypeError as e:
    # this EvalConfig requires graph_dir/embeddings_dir: pass them explicitly, even as None
    print('EvalConfig requires explicit retrieval dirs:', str(e)[:200])
    _eval_kwargs.pop('graph_dir', None)
    _eval_kwargs.pop('embeddings_dir', None)
    eval_config = EvalConfig(**_eval_kwargs, graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR)

evaluator = Evaluator(eval_config)
predictions = []
ab_rows = []

for idx, task in enumerate(SAMPLE_TASKS, start=1):
    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    TASK_TAG.write_text(task.instance_id)   # tags this task's model calls in the trace
    result = run_sync(
        evaluator.evaluate_task,
        task=task,
        task_index=idx,
        total_tasks=len(SAMPLE_TASKS),
    )
    patch = (result.agent_patch or '').strip()
    predictions.append({'id': task.instance_id, 'prediction': patch if patch else 'NO_PATCH'})
    ab_rows.append({'id': task.instance_id, 'resolved': bool(result.resolved), 'patch_chars': len(patch),
                    'tool_calls': result.tool_calls, 'seconds': round(result.duration_seconds, 1)})
    print(
        f'  -> resolved={result.resolved}, '
        f'exit_code={result.test_exit_code}, '
        f'patch_chars={len(patch)}, '
        f'tool_calls={result.tool_calls}, '
        f'duration={result.duration_seconds:.1f}s'
    )

solved = sum(r['resolved'] for r in ab_rows)
print(f'\n==> {ARM}: resolved {solved}/{len(ab_rows)} held-out tasks  (dtype={globals().get("SERVE_DTYPE")}, {max_time_minutes:.0f} min/task)')
with open(WORKING_DIR / f'ab_{ARM}.json', 'w') as f:
    json.dump({'arm': ARM, 'resolved': solved, 'n': len(ab_rows), 'dtype': globals().get('SERVE_DTYPE'),
               'task_minutes': max_time_minutes, 'tasks': ab_rows}, f, indent=1)
display(pd.DataFrame(ab_rows))

# behaviour metrics from the proxy trace (loops, repeats, first edit, thoughts)
TASK_TAG.write_text('')
_ab_path = WORKING_DIR / f'ab_{ARM}.json'
beh = run_metrics(str(TRACE_PATH), str(_ab_path))
_ab = json.load(open(_ab_path))
_ab['behaviour'], _ab['per_task_behaviour'] = beh['summary'], beh['per_task']
json.dump(_ab, open(_ab_path, 'w'), indent=1)
print(json.dumps(beh['summary'], indent=1))
