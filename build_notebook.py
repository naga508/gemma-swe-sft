"""Builds gemma_e2b_sft.ipynb from the tested source files (so notebook == tested code)."""
import json
from pathlib import Path
here = Path(__file__).parent
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
wf = lambda name: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": f"%%writefile {name}\n" + (here / name).read_text()})

md("""
# Gemma 4 E2B — SFT into a SWE agent (LoRA)

Trains a LoRA adapter on agent trajectories in the exact tool format of the `swegemma` harness.

**Data**
1. **Synthetic demonstrations** — each train task's reference patch turned into an expert tool-call trajectory (git grep → read → edit_file → compile check → git diff → submit). Every command is executed in the real repo snapshot, and every trajectory is checked to reproduce the reference patch byte-for-byte.
2. **Real passing rollouts** (optional) — harvested from a harness results dir; these carry genuine test runs.

**Before running:** GPU T4 x2 (or P100), Internet ON (pip), and inputs attached:
- the competition data (needs `tasks.jsonl` + `snapshots/`)
- Gemma 4 → **Transformers** → `gemma-4-e2b-it` (full-precision weights to train on)

Held-out **val** tasks are never used for training; evaluate the adapter on them with the starter notebook's Evaluator.
""")
code("""
!pip install -q -U "transformers>=4.57" accelerate peft bitsandbytes
import transformers, peft, torch; print(transformers.__version__, peft.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
""")
md("## Source files (identical to the tested kit)")
for f in ["sft_common.py", "synth_trajectories.py", "split_tasks.py", "collect_trajectories.py", "train_lora.py"]:
    wf(f)
md("## 1. Find the data, self-test, split")
code("""
import glob, os, json, subprocess
tasks = sorted(glob.glob("/kaggle/input/**/tasks.jsonl", recursive=True))
snaps = sorted(d for d in glob.glob("/kaggle/input/**/snapshots", recursive=True) if os.path.isdir(d))
print("tasks.jsonl:", tasks); print("snapshots:", snaps)
TASKS, SNAPS = tasks[0], snaps[0]
row = json.loads(open(TASKS).readline())
assert row.get("patch"), "this tasks.jsonl has no reference `patch` field -- pick the dev/demo split that does"
print("fields:", list(row))
!python synth_trajectories.py --selftest
!python collect_trajectories.py --selftest
!python split_tasks.py --tasks {TASKS} --out-dir splits --val-pct 20
""")
md("## 2. Synthesize demonstrations for the TRAIN split")
code("""
!python synth_trajectories.py --tasks {TASKS} --snapshots-dir {SNAPS} --ids splits/train_ids.json --out data/sft_synth.jsonl
""")
code("""
# Inspect one trajectory: does it look like what a good agent would do?
r = json.loads(open("data/sft_synth.jsonl").readline())
print(r["instance_id"])
for m in r["messages"][2:]:
    if m.get("tool_calls"):
        f = m["tool_calls"][0]["function"]; print(f"> {m['content']}\\n  {f['name']} {f['arguments'][:200]}")
    elif m["role"] == "tool":
        print("  <-", m["content"][:200])
    else:
        print("FINAL:", m["content"])
""")
md("""
## 3. (Optional) add real passing rollouts
If you have a harness results dir from running an agent on the **train** tasks (e.g. the 31B agent via the starter notebook's Evaluator), harvest its resolved trajectories. First `--inspect` one trace to confirm the format is detected as ATIF.
""")
code("""
RESULTS = None   # e.g. "/kaggle/working/results/train_31b"
if RESULTS:
    one = sorted(glob.glob(f"{RESULTS}/traces/trace_*.json"))[0]
    !python collect_trajectories.py --inspect {one}
    !python collect_trajectories.py --results-dir {RESULTS} --val-ids splits/val_ids.json --out data/sft_rollouts.jsonl
SFT_FILES = "data/sft_synth.jsonl" + (" data/sft_rollouts.jsonl" if RESULTS else "")
print(SFT_FILES)
""")
md("## 4. Dry run — rendering, loss mask, lengths (no GPU work)\nCheck: examples kept, length p90 under the limit, and that the printed *trained tokens* are assistant text / tool calls only.")
code("""
!python train_lora.py --sft {SFT_FILES} --dry-run
""")
md("## 5. Train\nFirst a 2-step smoke test: it checks memory, that the loss is finite, and estimates the full run time.")
code("""
!python train_lora.py --sft {SFT_FILES} --max-steps 2
""")
code("""
!python train_lora.py --sft {SFT_FILES} --out adapters/coder_lora --epochs 2 --rank 16 --lr 2e-4
!cd adapters && zip -qr /kaggle/working/coder_lora.zip coder_lora && ls -la /kaggle/working/coder_lora.zip
""")
md("""
## 6. Evaluate on the held-out val split
In a copy of the starter notebook (it has the harness wheelhouse attached): add this notebook's output as an input, point the agent at the adapter, and run the Evaluator on `splits/val_ids.json` twice — with and without the adapter, same config, same seed. Report both resolution rates; with ~25 val tasks, a difference of 1–2 tasks is noise, so repeat runs before claiming a gain.
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(here / "gemma_e2b_sft.ipynb").write_text(json.dumps(nb, indent=1))
print("cells:", len(cells))
