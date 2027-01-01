# ReAct A/B on Gemma 4 26B A4B

The E2B A/B ended with the fine-tuned adapter looping: 5 of 22 runs hit the 28-call cap
without a single edit. The synthetic training data is part of the reason: the text between
tool calls is templated, so the model never saw thoughts that track progress. The ReAct
paper (Yao et al., ICLR 2023) shows exactly this failure for templated "inner monologue"
thoughts (ReAct-IM: 53% vs 71% on ALFWorld) and for agents that act without thoughts.

This experiment asks the prompting question first, on a much stronger model:

| | base arm | react arm |
|---|---|---|
| model | Gemma 4 26B A4B, 4-bit GGUF (`bartowski/google_gemma-4-26B-A4B-it-GGUF`, Q4_K_M), llama.cpp on 2×T4 | same |
| system prompt | the competition agent's prompt (`sft_common.DEFAULT_SYSTEM_PROMPT`) | same + [`react_addendum.md`](react_addendum.md) |
| native thinking | off (`--reasoning-budget 0`) | off |
| tools, sampling, budget | 6 tools, temperature 0.2, 28 tool calls, 20 min per task | same |
| tasks | the 22 held-out val tasks of the E2B A/B | same |

The ReAct section asks for one thought before every call, in a fixed shape:
`Thought: [call N/28] Progress: <new fact from the last result> | Next: <one subgoal>`,
plus rules that target the observed failures: progress must cite something new, never
repeat an identical call, change approach after two calls with nothing new, edit by call 12.

## Results

Run 1 — a single headless Kaggle commit (GPU T4 ×2, 8h 50m), both arms on the 22 held-out
val tasks, paired per task.

| metric | base | react | paired sign test |
|---|---|---|---|
| resolved | 4 / 22 | 2 / 22 | p = 0.50 |
| produced a patch | 20 / 22 | 17 / 22 | p = 0.375 |
| mean repeat rate | 0.181 | 0.272 | — |
| mean thought rate | 0.00 | 0.17 | — |

The manipulation worked: the react arm's thought rate went from 0 to 0.17, so the model did
start narrating a thought before acting. The thoughts did not help. Resolved dropped from 4 to
2, fewer tasks produced a patch at all (20 → 17), and the repeat rate rose (0.18 → 0.27) — the
extra reasoning made this small, 4-bit model loop more and converge less, not better. None of
it is significant at n = 22 (only two discordant resolved pairs, both favouring base), so the
honest reading is: **on Gemma 4 26B A4B, ReAct-style prompting changes behaviour as intended
but yields no benefit and a directional regression.** That matches the ReAct paper's own caveat
that forced/templated reasoning can underperform, and this README's prior note that one or two
resolved tasks is noise — the behaviour metrics are the more reliable readout, and for react
they point the wrong way.

Open question for the next run: does a model with more capacity convert the extra reasoning
into resolved tasks where this one can't? (Plus, per the training plan, bootstrapping SFT data
from any resolved react rollouts on TRAIN tasks.)

## Files

- `setup_cell.py`: the prompt-arm switch; writes the agent for one arm.
- `serve_cell.py`: builds llama.cpp for the T4 (sm 7.5), downloads the GGUF, starts
  `llama-server` behind a small proxy. The proxy drops unsupported request fields, strips
  earlier `reasoning_content` from the history (Gemma 4's chat template can re-inject it and
  cause repetition loops in multi-turn tool use), and logs every model call tagged with the
  current task to `traces_<arm>.jsonl`.
- `build_react_notebook.py`: turns the E2B A/B notebook into `gemma_26b_react_ab.ipynb`.
- [`../trace_metrics.py`](../trace_metrics.py): behaviour metrics from the trace log
  (repeat rate, repeat streaks, first edit, failed edits, thought rate, repeated thoughts)
  and the paired comparison with exact sign tests.
- [`../export_rollouts.py`](../export_rollouts.py): resolved runs → `{messages, tools}`
  SFT records, the ReAct paper's bootstrapping recipe for training a smaller model.

## Running it

1. `python eval/react/build_react_notebook.py gemma_e2b_ab_eval.ipynb gemma_26b_react_ab.ipynb`
2. On Kaggle: GPU T4 ×2, **Internet on**, attach the competition data and the harness
   wheelhouse (as in the E2B A/B). No model input is needed.
3. Run with `PROMPT_ARM = 'base'`, then with `'react'`. Each arm writes
   `ab_26b_<arm>.json` (resolved, patch size, behaviour metrics) and `traces_26b_<arm>.jsonl`.
   First run: ~15 min to build llama.cpp and ~5 min to download 17 GB.
4. The last cell compares the arms once both `ab_26b_*.json` files are present.

## What the result can and cannot say

With 22 tasks, a difference of one or two resolved tasks is noise. The behaviour metrics
(repeat rate, never-edited tasks, first edit call) move more and are paired per task, so they
are the main readout; resolved counts need repeat runs before claiming a gain.

The 26B model is not one of the competition's allowed models, so this is a research run,
not a submission. Training 26B is out of reach on T4s; the planned next step is to export
the react arm's resolved runs on TRAIN tasks (`export_rollouts.py`) and fine-tune E4B or
12B on them, then rerun the E2B-style A/B.
