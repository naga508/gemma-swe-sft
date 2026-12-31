# Running the 26B ReAct A/B on Kaggle (thin notebook)

A freshly *imported* `.ipynb` lands on Kaggle's default Python 3.13 image, which does
**not** have the competition's `swegemma` harness (it's preinstalled only in the
competition's Python 3.12 environment). So don't import the notebook. Instead:

1. Open your working Gemma 4 Developer Agent notebook (the one that already runs the
   harness) and choose **Copy & Edit**. The fork keeps Python 3.12 + `swegemma`.
2. Keep its first cells (env/install, dataset load, graph helpers) — they already work.
3. Delete the old A/B / serving / evaluation cells and add the cells below.
4. Settings: **GPU T4 ×2**, **Internet on**.

The cells below are short on purpose: the heavy code (setup, llama.cpp serving, the
evaluation loop and trace metrics) is pulled from this repo at run time, so there's
nothing large to paste. The files live in `eval/react/kaggle/`.

## Cell A — choose arm + clone the repo
```python
PROMPT_ARM = 'base'     # run the whole notebook with 'base', then again with 'react'
MAX_TASKS  = 5          # quick timing/smoke subset; set to None for the full 22 val tasks
import subprocess, sys, os
REPO = '/tmp/repo'
if not os.path.isdir(REPO):
    subprocess.run(['git','clone','-q','-b','react-26b',
                    'https://github.com/naga508/gemma-swe-sft', REPO], check=True)
sys.path.insert(0, REPO)
K = f'{REPO}/eval/react/kaggle'
print('arm =', PROMPT_ARM, '| MAX_TASKS =', MAX_TASKS)
```

## Cell B — build the agent for this arm
```python
exec(open(f'{K}/setup.py').read(), globals())
```

## Cell C — serve Gemma 4 26B A4B with llama.cpp (ends with a tool-call smoke test)
```python
exec(open(f'{K}/serve.py').read(), globals())
```
Stop after this cell the first time and confirm `tool-call smoke test PASSED` before
running the evaluation.

## Cell D — run the evaluation + behaviour metrics for this arm
```python
exec(open(f'{K}/evaluate.py').read(), globals())
```
Writes `ab_26b_<arm>.json` and `traces_26b_<arm>.jsonl` to `/kaggle/working`.

## Cell E — paired comparison (after both arms exist)
```python
exec(open(f'{K}/compare.py').read(), globals())
```

## Order of runs
1. `PROMPT_ARM='base'`, `MAX_TASKS=5` → check timing + smoke test.
2. `PROMPT_ARM='base'`, `MAX_TASKS=None` → full base arm.
3. New session, `PROMPT_ARM='react'`, `MAX_TASKS=None` → full react arm.
4. Cell E → paired sign tests + behaviour-metric deltas.

If you edit the code in the repo, re-run Cell A with `REPO` removed first (or
`rm -rf /tmp/repo`) so it re-clones.
