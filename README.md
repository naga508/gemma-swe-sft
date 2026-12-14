# gemma-swe-sft — fine-tuning Gemma 4 E2B into a SWE agent

[![tests](https://github.com/naga508/gemma-swe-sft/actions/workflows/tests.yml/badge.svg)](https://github.com/naga508/gemma-swe-sft/actions/workflows/tests.yml)

Fine-tuning the smallest Gemma 4 model to fix real repository bugs as a tool-using
agent: verified training data generation, QLoRA SFT with assistant-only loss, and a
held-out evaluation plan.

**Status:** data pipeline and tests complete (CI runs them on every push).
Training and the held-out A/B are next; results will be added here, including if the
fine-tune does not help.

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

## Known limits (state these in any write-up)

- Synthetic trajectories never run pytest (no test environment outside the harness
  sandbox) and use templated narration. They teach *navigation and edit mechanics*, not
  verification. Real rollouts supply that.
- The user prompt approximates the harness's `build_agent_prompt`. For best fidelity,
  paste the exact opening message from a real trace into `sft_common.build_user_prompt`.
- Patches that delete files, touch binaries, or exceed 12 hunks are skipped.
- The LoRA must be trained on full-precision weights; serving it on the QAT checkpoint
  needs a quick check that quality holds.
