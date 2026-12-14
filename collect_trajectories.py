#!/usr/bin/env python3
"""Harvest SUCCESSFUL agent trajectories from a harness results dir into SFT data.

Pipeline position: run `swegemma eval` (or the notebook Evaluator) over the TRAIN
split first; it writes results/<run>/{task_results.jsonl, traces/trace_<id>.json}.
This script keeps only the tasks that resolved, converts each trajectory into an
OpenAI-style {messages, tools} record, drops anything in the val set, and writes
sft.jsonl. Training then applies the tokenizer's chat template to these records,
so we never hand-encode Gemma 4's tool format.

IMPORTANT: the exact SessionTrace (ATIF v1.7) schema isn't pinned here. The
schema-specific extraction is isolated in `normalize_trace()`. Run with
`--inspect <trace.json>` to print its structure, then we finalize that one
function. Everything else (filtering, val exclusion, output format) is final and
is exercised by the synthetic self-test (`python collect_trajectories.py --selftest`).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_common import TOOLS  # one schema for real + synthetic data


# ---- the target SFT record format (final) ----
# {"instance_id": str,
#  "messages": [ {"role":"system","content":...},
#                {"role":"user","content":...},
#                {"role":"assistant","content":..., "tool_calls":[{"id","type":"function",
#                     "function":{"name","arguments": <json string>}}]},
#                {"role":"tool","tool_call_id":...,"content": <result string>},
#                ...,
#                {"role":"assistant","content": <final summary>} ],
#  "tools": [ {"type":"function","function":{"name","description","parameters":{...}}} ] }


def _text(x):
    """ATIF message may be a string or a list of content parts."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in x)
    return json.dumps(x, ensure_ascii=False)


def normalize_atif(trace: dict, keep_reasoning=False) -> list:
    """ATIF v1.x (Harbor Agent Trajectory Interchange Format) -> OpenAI-style messages.
      steps[i] = {"source": "system"|"user"|"agent", "message": str|parts,
                  "reasoning_content": str?, "tool_calls": [{"tool_call_id","function_name","arguments"}],
                  "observation": {"results": [{"source_call_id", "content"}]}}"""
    msgs = []
    for st in trace.get("steps", []):
        src = st.get("source")
        if src in ("system", "user"):
            msgs.append({"role": src, "content": _text(st.get("message"))})
            continue
        calls = []
        for tc in st.get("tool_calls") or []:
            args = tc.get("arguments", {})
            calls.append({"id": tc.get("tool_call_id") or f"call_{len(msgs)}_{len(calls)}", "type": "function",
                          "function": {"name": tc.get("function_name") or tc.get("name"),
                                       "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
        m = {"role": "assistant", "content": _text(st.get("message"))}
        if keep_reasoning and st.get("reasoning_content"):
            m["reasoning_content"] = st["reasoning_content"]
        if calls:
            m["tool_calls"] = calls
        if not calls and not m["content"].strip():
            continue                                   # thought-only step with nothing to learn
        msgs.append(m)
        results = (st.get("observation") or {}).get("results") or []
        by_id = {r.get("source_call_id"): r for r in results}
        for i, c in enumerate(calls):                  # one tool message per call, in call order
            r = by_id.get(c["id"]) or (results[i] if i < len(results) else None)
            if r is not None:
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": _text(r.get("content"))})
    return msgs


def is_atif(trace: dict) -> bool:
    steps = trace.get("steps")
    return (str(trace.get("schema_version", "")).upper().startswith("ATIF")
            or (isinstance(steps, list) and steps and isinstance(steps[0], dict) and "source" in steps[0]))


def normalize_trace(trace: dict, keep_reasoning=False) -> list:
    if is_atif(trace):
        return normalize_atif(trace, keep_reasoning)
    return normalize_legacy(trace)


def normalize_legacy(trace: dict) -> list:
    """SessionTrace -> OpenAI-style messages. SCHEMA-DEPENDENT: adjust the key
    names below once we see a real trace_<id>.json (`--inspect`).

    Assumed shape (defensive; tolerant of a few common layouts):
      trace["system"]            -> system prompt (str)         [optional]
      trace["initial_prompt"]    -> first user message (str)    [optional]
      trace["steps"] (or "events"/"trajectory") -> list of step dicts, each:
          step["role"] in {"assistant","tool"}  (or inferred)
          step["text"]/"content"/"thought"      -> assistant text
          step["tool_calls"] -> [{"name","arguments"|"args"}]   OR
          step["tool_call"]  -> {"name","arguments"}
          step["tool_result"]/"observation"/"output" -> result (str/obj)
    """
    msgs = []
    if trace.get("system"):
        msgs.append({"role": "system", "content": trace["system"]})
    first = trace.get("initial_prompt") or trace.get("prompt") or trace.get("problem_statement")
    if first:
        msgs.append({"role": "user", "content": first})

    steps = trace.get("steps") or trace.get("events") or trace.get("trajectory") or []
    call_counter = 0
    for step in steps:
        role = step.get("role")
        text = step.get("text") or step.get("content") or step.get("thought") or ""
        tool_calls = step.get("tool_calls")
        if tool_calls is None and step.get("tool_call"):
            tool_calls = [step["tool_call"]]

        if tool_calls:
            norm_calls = []
            for tc in tool_calls:
                name = tc.get("name") or tc.get("function", {}).get("name")
                args = tc.get("arguments", tc.get("args", {}))
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                call_counter += 1
                norm_calls.append({"id": f"call_{call_counter}", "type": "function",
                                   "function": {"name": name, "arguments": args}})
            msgs.append({"role": "assistant", "content": text, "tool_calls": norm_calls})
            result = step.get("tool_result", step.get("observation", step.get("output")))
            if result is not None:
                if not isinstance(result, str):
                    result = json.dumps(result, ensure_ascii=False)
                msgs.append({"role": "tool", "tool_call_id": norm_calls[0]["id"], "content": result})
        elif role == "tool" or step.get("tool_result") is not None:
            result = step.get("tool_result", step.get("observation", step.get("output", text)))
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False)
            if msgs and msgs[-1]["role"] == "assistant" and msgs[-1].get("tool_calls"):
                msgs.append({"role": "tool", "tool_call_id": msgs[-1]["tool_calls"][0]["id"], "content": result})
        elif text:
            msgs.append({"role": "assistant", "content": text})
    return msgs




def resolved_ids(results_dir: Path) -> set:
    ids = set()
    tr = results_dir / "task_results.jsonl"
    if not tr.exists():
        return ids
    for line in open(tr):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("resolved") is True or row.get("score") == 1.0:
            ids.add(row.get("instance_id") or row.get("id"))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--val-ids", help="splits/val_ids.json (excluded from SFT)")
    ap.add_argument("--out", default="sft.jsonl")
    ap.add_argument("--inspect", help="print the structure of one trace_*.json and exit")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--keep-reasoning", action="store_true", help="keep the model's thinking text")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.inspect:
        t = json.load(open(args.inspect))
        print("top-level keys:", list(t))
        for k in ("steps", "events", "trajectory"):
            if k in t and t[k]:
                print(f"{k}[0] keys:", list(t[k][0]))
                agent = next((s for s in t[k] if s.get("tool_calls")), None)
                if agent:
                    print("first step with tool_calls:", json.dumps(agent, ensure_ascii=False)[:1500])
                break
        print("detected format:", "ATIF" if is_atif(t) else "legacy/unknown")
        return

    results = Path(args.results_dir)
    val = set(json.load(open(args.val_ids))) if args.val_ids else set()
    kept = resolved_ids(results) - val
    print(f"resolved (minus val): {len(kept)} tasks")

    n = 0
    with open(args.out, "w") as f:
        for iid in sorted(kept):
            tp = results / "traces" / f"trace_{iid}.json"
            if not tp.exists():
                print("  missing trace:", iid); continue
            msgs = normalize_trace(json.load(open(tp)), args.keep_reasoning)
            if sum(1 for m in msgs if m["role"] == "assistant") == 0:
                print("  no assistant turns, skipping:", iid); continue
            f.write(json.dumps({"instance_id": iid, "source": "rollout", "messages": msgs, "tools": TOOLS}) + "\n")
            n += 1
    print(f"wrote {n} SFT records to {args.out}")


def _selftest():
    synthetic = {
        "system": "You are an autonomous software engineer.",
        "initial_prompt": "Problem: median([1,2,3,4]) should be 2.5, returns 3.",
        "steps": [
            {"role": "assistant", "text": "Localize the bug.",
             "tool_calls": [{"name": "run_command", "arguments": {"command": "git grep -nF 'def median'"}}],
             "tool_result": {"status": "ok", "stdout": "stats.py:4:def median(xs):"}},
            {"role": "assistant", "text": "Fix the even case.",
             "tool_call": {"name": "edit_file", "arguments": {"filepath": "stats.py",
                "old_string": "return ys[n // 2]", "new_string": "return (ys[n//2-1]+ys[n//2])/2 if n%2==0 else ys[n//2]"}},
             "observation": {"status": "ok", "strategy": "exact"}},
            {"role": "assistant", "text": "Verify.",
             "tool_calls": [{"name": "run_command", "args": {"command": "python -m pytest tests/test_stats.py -q"}}],
             "output": "1 passed"},
            {"role": "assistant", "text": "submit.",
             "tool_calls": [{"name": "submit_patch", "arguments": {}}],
             "tool_result": {"status": "ok", "patch_size": 80, "files_changed": 1}},
            {"role": "assistant", "text": "Fixed median for even-length input."},
        ],
    }
    msgs = normalize_trace(synthetic)
    roles = [m["role"] for m in msgs]
    assert roles[0] == "system" and roles[1] == "user", roles
    assert any(m["role"] == "assistant" and m.get("tool_calls") for m in msgs)
    assert any(m["role"] == "tool" for m in msgs)
    assert roles[-1] == "assistant" and "tool_calls" not in msgs[-1]
    # every tool message follows an assistant tool_call
    for i, m in enumerate(msgs):
        if m["role"] == "tool":
            assert msgs[i-1]["role"] == "assistant" and msgs[i-1].get("tool_calls")
    print("legacy SELFTEST OK — normalized", len(msgs), "messages, roles:", roles)

    atif = {"schema_version": "ATIF-v1.7", "session_id": "x", "steps": [
        {"step_id": 1, "source": "system", "message": "SYS"},
        {"step_id": 2, "source": "user", "message": [{"type": "text", "text": "Problem: median..."}]},
        {"step_id": 3, "source": "agent", "message": "", "reasoning_content": "thinking only"},
        {"step_id": 4, "source": "agent", "message": "Localize.", "reasoning_content": "hmm",
         "tool_calls": [{"tool_call_id": "a1", "function_name": "run_command", "arguments": {"command": "git grep -nF 'def median'"}},
                        {"tool_call_id": "a2", "function_name": "run_command", "arguments": {"command": "git ls-files '*stats*'"}}],
         "observation": {"results": [{"source_call_id": "a2", "content": "stats.py"},
                                     {"source_call_id": "a1", "content": "stats.py:4:def median(xs):"}]}},
        {"step_id": 5, "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "b1", "function_name": "submit_patch", "arguments": {}}],
         "observation": {"results": [{"source_call_id": "b1", "content": "{\"status\": \"ok\", \"patch_size\": 80}"}]}},
        {"step_id": 6, "source": "agent", "message": "Fixed median."}]}
    am = normalize_trace(atif)
    r = [m["role"] for m in am]
    assert r == ["system", "user", "assistant", "tool", "tool", "assistant", "tool", "assistant"], r
    assert am[1]["content"] == "Problem: median..."
    assert am[3]["tool_call_id"] == "a1" and "def median" in am[3]["content"]   # results re-ordered to call order
    assert "reasoning_content" not in am[2] and normalize_trace(atif, True)[2]["reasoning_content"] == "hmm"
    print("ATIF SELFTEST OK — roles:", r)


if __name__ == "__main__":
    main()
