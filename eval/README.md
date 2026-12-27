# Held-out A/B evaluation

The adapter is evaluated with the official `swegemma` harness, served by vLLM with
LoRA, on the **22 val tasks** that were never used for training (`splits/val_ids.json`,
shipped inside `coder_lora.zip`).

Two runs of the same notebook, differing only in `USE_ADAPTER`:

| | base | adapter |
|---|---|---|
| model | `gemma-4-e2b-it-qat-w4a16-ct` | same + `coder_lora` |
| agent | single agent, 6 tools, the training system prompt (`sft_common.DEFAULT_SYSTEM_PROMPT`), temperature 0.2, thinking budget 256 | same |
| tasks | 22 held-out val tasks | same |
| budget | 10 min, 28 tool calls, 240 s per command | same |

How it is built: a copy of the competition's getting-started notebook (not included
here) with three changes:
1. `MODEL_NAME = 'gemma-4-e2b-it-qat-w4a16-ct'`
2. `ab_setup_cell.py` inserted before the vLLM cell: it writes the agent used in the
   competition (whose prompt and tools are exactly those in the training data), adds
   the adapter in the adapter arm, and points the notebook at it
3. the evaluation cell runs on the val tasks (budget from the agent's
   `eval_config.yaml`: 10 min, 28 tool calls, 240 s per command) and writes
   `ab_<arm>.json` with the resolved count and per-task results

Note: the adapter was trained on the full-precision E2B weights and is served on the
QAT (w4a16) checkpoint the harness uses; the A/B measures it in that setting.

With 22 tasks, a difference of 1-2 tasks is within noise; repeat runs (different
seeds) before claiming a gain.

## Next: ReAct prompting on Gemma 4 26B

See [`react/README.md`](react/README.md): the same 22 val tasks, Gemma 4 26B A4B served with llama.cpp on 2×T4, harness prompt vs ReAct prompt, with per-task behaviour metrics ([`trace_metrics.py`](trace_metrics.py)).
