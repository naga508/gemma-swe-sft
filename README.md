# gemma-swe-sft — fine-tuning Gemma 4 E2B into a SWE agent

[![tests](https://github.com/naga508/gemma-swe-sft/actions/workflows/tests.yml/badge.svg)](https://github.com/naga508/gemma-swe-sft/actions/workflows/tests.yml)

Fine-tuning the smallest Gemma 4 model to fix real repository bugs as a tool-using
agent: verified training data generation, QLoRA SFT with assistant-only loss, and a
held-out evaluation plan.

**Status:** first adapter trained and evaluated. **Result: no improvement.** On 22
held-out tasks both the base model and the adapter resolved 0, and the adapter produced
a patch far less often (4/22 vs 13/22). Details and what this suggests are below.

New to SFT? See [docs/how_sft_works.md](docs/how_sft_works.md) for a toy example.

Built on the harness from Kaggle's Gemma 4 Developer Agent competition (`swegemma`);
the competition is over, so this is an independent research project.

## Method

You can't improve an *agent* by SFT on final diffs. You have to train on the tool-use loop,
in the exact format the model sees at inference (same system prompt, same opening user
message, same tools, same observation JSON). Two data sources:

1. **Synthetic demonstrations** (`synth_trajectories.py`): each train task's *reference
   patch* is turned into the tool calls an expert would make:
   `git grep` the enclosing function → `sed -n` read the region → one minimal, unique
   `edit_file` per change site (`write_file` for new files) → `py_compile` → `git diff` →
   `submit_patch` → one-line summary. Every command is **executed in the real repo
   snapshot**, so observations are real, and every trajectory is **verified to reproduce
   the reference patch byte-for-byte** (otherwise it is dropped). Test-file hunks are
   excluded, as the harness strips them.
2. **Real passing rollouts** (`collect_trajectories.py`): resolved runs from the harness
   (ATIF v1.x traces), which add what synthetic data lacks: real test runs, recovery from
   failed edits, genuine reasoning. Upweighted 2× in training.

Then **QLoRA SFT** (`train_lora.py`) with loss on assistant tokens only, and an A/B on the
**val** split, which is never trained on.

## Files

| file | what | status |
|---|---|---|
| `sft_common.py` | system prompt (agent v2), tool schemas, user-prompt builder, observation shapes | shared |
| `split_tasks.py` | reproducible train/val split by hash of `instance_id`; prints a per-repo breakdown | tested |
| `synth_trajectories.py` | reference patch → verified demonstration trajectory | self-test + fuzz (0 mismatches over 300 random multi-site patches on real stdlib code) |
| `collect_trajectories.py` | harness results → `{messages, tools}` (ATIF + legacy parsers) | self-tested; confirm on one real trace with `--inspect` |
| `train_lora.py` | QLoRA SFT, assistant-only loss via prefix rendering, drops (doesn't truncate) long examples, fp32 compute on T4/P100 (no bf16) | masking tested with a mock template; training needs a Kaggle GPU |
| `gemma_e2b_sft.ipynb` | Kaggle notebook running all of the above (built from these files by `build_notebook.py`) | |
| `tests/` | `fuzz_synth.py`, `e2e_cli.py`, `test_mask.py` | run with `make test` |

## Verify it yourself (no GPU, no pip installs: stdlib + git)

```bash
make test        # self-tests, loss-mask check, end-to-end CLI, 300-patch fuzz
```

## Run (Kaggle: GPU, Internet ON, competition data + Gemma 4 E2B Transformers weights attached)

```bash
python split_tasks.py --tasks $DATA/tasks.jsonl --out-dir splits --val-pct 20
python synth_trajectories.py --tasks $DATA/tasks.jsonl --snapshots-dir $DATA/snapshots \
       --ids splits/train_ids.json --out data/sft_synth.jsonl
# optional: real rollouts from a harness run over the TRAIN tasks
python collect_trajectories.py --inspect results/train_run/traces/trace_<id>.json
python collect_trajectories.py --results-dir results/train_run --val-ids splits/val_ids.json \
       --out data/sft_rollouts.jsonl
python train_lora.py --sft data/sft_synth.jsonl data/sft_rollouts.jsonl --dry-run   # check mask + lengths
python train_lora.py --sft data/sft_synth.jsonl data/sft_rollouts.jsonl --out adapters/coder_lora
```

Then evaluate on `splits/val_ids.json` with the starter notebook's Evaluator, with and
without the adapter, same config. With about 25 val tasks, ±1–2 tasks is noise, so repeat
runs before claiming a gain.

## Results so far

**Data** (107 train tasks): 91 synthetic trajectories, each verified to reproduce its
reference patch. Dropped 16: 12 with more than 12 hunks, 3 whose patch edits a file
missing from the snapshot, 1 with no unique edit anchor. 71 fit the 6,144-token limit.

**Training** (Kaggle, one Tesla T4, fp32 compute over a 4-bit base):

| setting | value |
|---|---|
| base | `gemma-4-e2b-it` (Transformers weights), audio/vision encoders removed |
| LoRA | rank 16, alpha 32, attention + MLP projections of the language model (24.2M params) |
| schedule | 2 epochs, lr 2e-4 cosine, effective batch 8 → 10 optimizer steps |
| max length | 6,144 tokens (8,192 ran out of memory on a 15 GB T4) |
| time / memory | 1 h 37 min, peak 11.3 GiB |

| | epoch 1 | epoch 2 | mean |
|---|---|---|---|
| training loss (assistant tokens only) | 1.194 | 0.489 | 0.842 |

The adapter weights check out: all 205 LoRA B matrices moved from their zero
initialisation, no NaN/Inf. Training loss on 71 examples says the model fits the
demonstrations, **not** that it fixes more bugs: that is what the held-out A/B in
[`eval/`](eval/README.md) measures.

## Held-out A/B (first adapter)

Same agent (system prompt, 6 tools, 28-call budget), same 22 val tasks never used in
training, official `swegemma` harness; the only difference is the merged LoRA.
Serving: Kaggle 2x T4, `transformers serve` in **float16** (vLLM's Gemma 4 attention
kernel needs more shared memory than a T4 has), **15 min wall-clock per task**.

| | base E2B | E2B + adapter |
|---|---|---|
| resolved | **0 / 22** | **0 / 22** |
| produced a patch | 13 / 22 | 4 / 22 |
| hit the 28-call limit | 1 | 6 (5 of them with no edit) |
| hit the 15-min limit | 9 | 11 |
| mean tool calls | 11.3 | 17.0 |

Per-task results: [`eval/results/`](eval/results/).

Paired on "produced a patch": base-only 10 tasks, adapter-only 1 (exact sign test
p ≈ 0.012). So on this setup the adapter **made the agent worse at committing to an
edit**: it spends its budget calling tools without changing the code.

Reading of the result (hypotheses, not yet verified against traces):
- The synthetic trajectories are all clean successes (find → read → edit → submit in
  ~6 calls). The model never saw a failed `edit_file`, a wrong guess or a recovery, so
  when reality diverges it has no learned behaviour for it and loops.
- Only 71 examples, 10 optimizer steps; trained on full-precision weights but served
  in fp16, which rounds away part of the small LoRA deltas.
- Base E2B also resolves 0 here, so "resolved" has no signal at this model size and
  budget; patch-level metrics (right file edited, patch applies) are needed to see
  smaller effects.

### Related findings

An independent competitor, Ritesh (`moonstone34`), reached the same conclusion at much
larger scale: [331st place (silver) writeup](https://kaggle.com/competitions/gemma-4-developer-agent/writeups/331st-place-silver-offline-evals-context-tunin).
They trained three QLoRA adapters for the 31B model on thousands of real teacher
trajectories (DeepSeek, Qwen, Nebius) and every adapter lost to the base agent on paired
local evals. Their traces show the same failure family as ours: more repeated searches,
shell loops with far fewer `edit_file` calls, and more tasks ending with an empty patch,
even when validation loss looked good (held-out NLL 0.316). Their diagnosis was a
mismatch between the training trajectories and the model's own behaviour and pacing under
a 28-call, wall-clock-limited budget, and their recommended next step is on-policy
rejection sampling: train on the model's own verified rollouts.

Two further points from that writeup that bear on this evaluation:
- **Not every task is solvable.** They found that only 58 of the 129 public tasks are
  *sound* (the reference patch passes and an empty patch fails); the rest fail test
  collection or pass with no change. Our 22 val tasks have not been checked this way, so
  some of the 0/22 may be unsolvable by construction. A gold/empty control run per task
  is needed before reading resolve rates.
- **Scores are noisy.** Identical submissions moved by several tasks between runs, which
  is why the comparison above is paired per task.

Next steps: run gold/empty controls on the val tasks to find the solvable ones; inspect the adapter arm's traces for the looping pattern; add
failure-and-recovery trajectories (and real rollouts from a stronger model); evaluate
with patch-level metrics; re-run on hardware that can serve in bf16.

## Related findings

An independent public writeup from the same competition (a silver-medal entry; link:
_TODO_) reports the same outcome with far more compute: a custom TPU v5e-8 QLoRA stack,
three SFT runs on thousands of real trajectories from strong open-weight teachers, and
**every adapter scored below the un-tuned agent**. Their traces show the same failure
family as ours:

| their run | what went wrong | our run |
|---|---|---|
| shell-only teacher data mixed in | agent stayed in shell loops; 42/58 tasks with zero edits | adapter used all 28 calls without editing on 5/22 tasks; patches 13/22 → 4/22 |
| prompts truncated during packing | exact repeated searches nearly doubled | same looping signature (different cause: success-only synthetic data) |
| clean data, validation NLL 1.01 → 0.32 | still lost: slower teacher pacing ran out of clock | training loss 1.19 → 0.49, task behaviour worse |

Shared lesson: **lower training loss on agent trajectories does not predict a better
agent.** What matters is whether the data matches how *this* model behaves under *this*
budget (its own pacing, its own mistakes, recovery from failed edits). Both writeups
point to the same next step: on-policy rejection sampling in the exact harness.

Further points from that writeup:
- Gemma 4's global attention layers tie V to K, and frameworks handle this differently,
  so a `v_proj` adapter on those layers may not behave identically everywhere. (Our
  evaluation merges the adapter into the weights, which sidesteps the serving path.)
- Serving an unmerged LoRA in vLLM cost them ~15% decode speed and ~26% KV-cache
  capacity, which matters under a wall-clock budget.
- Re-scoring an identical submission moved the leaderboard score by up to 0.05, so
  small aggregate differences are noise; paired per-task comparisons are needed.

## Known limits (state these in any write-up)

- Synthetic trajectories never run pytest (no test environment outside the harness
  sandbox) and use templated narration. They teach *navigation and edit mechanics*, not
  verification. Real rollouts supply that.
- The user prompt approximates the harness's `build_agent_prompt`. For best fidelity,
  paste the exact opening message from a real trace into `sft_common.build_user_prompt`.
- Patches that delete files, touch binaries, or exceed 12 hunks are skipped.
- The 6,144-token limit drops the longest trajectories (19 of 90), so training slightly
  favours tasks with shorter trajectories.
- The LoRA must be trained on full-precision weights; serving it on the QAT checkpoint
  needs a quick check that quality holds.
