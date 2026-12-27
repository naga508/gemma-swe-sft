#!/usr/bin/env python3
"""Turn resolved agent runs into SFT records (the ReAct paper's bootstrapping recipe).

The ReAct paper fine-tuned smaller models on ~3,000 trajectories that a large model had
solved with ReAct prompting. Here: the 26B ReAct arm's resolved tasks, rebuilt from the
proxy trace log, written in the same {messages, tools} format as synth_trajectories.py,
so train_lora.py can train E4B/12B on them. Unlike the synthetic data, these
trajectories contain the model's own exploration, thoughts and recoveries.

Only resolved tasks are exported (hidden tests passed). Use TRAIN-split runs for
training data; runs on the 22 val tasks are for evaluation only (--allow-val overrides).

Usage:
  python eval/export_rollouts.py traces_26b_react.jsonl ab_26b_react.json --out data/rollouts_26b.jsonl
  python eval/export_rollouts.py --selftest
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_metrics import load_traces, rebuild  # noqa: E402

VAL_IDS_FROM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ab_base.json")


def trajectory(records):
    """Full conversation for one task, or None if it cannot be rebuilt cleanly."""
    head, turns, results, tools = rebuild(records)
    if len(head) != 2 or not turns:
        return None, tools
    msgs = list(head)
    for i, t in enumerate(turns):
        msgs.append(t)
        for tc in t.get("tool_calls") or []:
            cid = tc.get("id")
            if cid not in results:
                if i == len(turns) - 1:
                    return msgs, tools    # the run ended on this call; its result was never sent back
                return None, tools        # a result in the middle was lost (e.g. dropped by compaction)
            msgs.append({"role": "tool", "tool_call_id": cid, "content": results[cid]})
    return msgs, tools


def export(trace_path, ab_path, allow_val=False):
    ab = json.load(open(ab_path))
    resolved = {r["id"] for r in ab["tasks"] if r.get("resolved")}
    val = {r["id"] for r in json.load(open(VAL_IDS_FROM))["tasks"]} if os.path.exists(VAL_IDS_FROM) else set()
    out, skipped = [], {}
    for task, recs in load_traces(trace_path).items():
        if task not in resolved:
            continue
        if task in val and not allow_val:
            skipped[task] = "val task (held out)"
            continue
        msgs, tools = trajectory(recs)
        if msgs is None:
            skipped[task] = "could not rebuild the full trajectory"
            continue
        n_calls = sum(len(m.get("tool_calls") or []) for m in msgs)
        out.append({"messages": msgs, "tools": tools,
                    "meta": {"task": task, "source": ab.get("arm"), "tool_calls": n_calls}})
    return out, skipped


def selftest():
    import tempfile
    from trace_metrics import _fake_trace
    with tempfile.TemporaryDirectory() as d:
        tp, ap = os.path.join(d, "t.jsonl"), os.path.join(d, "ab.json")
        with open(tp, "w") as f:
            for r in _fake_trace():
                f.write(json.dumps(r) + "\n")
        json.dump({"arm": "26b_react", "tasks": [{"id": "A", "resolved": False}, {"id": "B", "resolved": True}]},
                  open(ap, "w"))
        recs, skipped = export(tp, ap)
        assert len(recs) == 1 and recs[0]["meta"]["task"] == "B", (recs, skipped)
        m = recs[0]["messages"]
        roles = [x["role"] for x in m]
        # the last call's result never reached the model, so the record ends on that call
        assert roles == ["system", "user"] + ["assistant", "tool"] * 3 + ["assistant"], roles
        assert m[2]["content"].startswith("Thought: [call 1/28]"), m[2]
        assert m[-1]["tool_calls"][0]["function"]["name"] == "edit_file" and recs[0]["tools"] == [{"x": 1}]
    print("export_rollouts selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="?")
    ap.add_argument("ab", nargs="?")
    ap.add_argument("--out", default="data/rollouts.jsonl")
    ap.add_argument("--allow-val", action="store_true", help="also export held-out val tasks (not for training)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.traces and a.ab):
        ap.error("give the trace log and the ab_<arm>.json file")
    recs, skipped = export(a.traces, a.ab, a.allow_val)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(recs)} trajectories to {a.out}")
    for task, why in skipped.items():
        print(f"  skipped {task}: {why}")


if __name__ == "__main__":
    sys.exit(main())
