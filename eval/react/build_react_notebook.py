#!/usr/bin/env python3
"""Build the 26B ReAct A/B notebook from the E2B A/B notebook (a copy of the competition's
getting-started notebook, not included in this repo; see eval/README.md).

Cells are found by content, not position, and replaced with the tested sources:
  A/B setup cell  -> eval/react/setup_cell.py (prompt arm switch; prompts filled in here)
  vLLM cell       -> eval/react/serve_cell.py (llama.cpp on 2xT4 + logging proxy)
  evaluation cell -> same loop, plus task tagging for the trace log and behaviour metrics
and two cells are added: trace_metrics.py written to disk, and a final paired comparison.

Usage: python eval/react/build_react_notebook.py gemma_e2b_ab_eval.ipynb gemma_26b_react_ab.ipynb
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from sft_common import DEFAULT_SYSTEM_PROMPT  # noqa: E402


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def find(cells, needle):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and needle in "".join(c["source"])]
    assert len(hits) == 1, f"expected one cell containing {needle!r}, found {hits}"
    return hits[0]


def patch(src, old, new):
    assert src.count(old) == 1, f"expected exactly one {old!r} in the evaluation cell"
    return src.replace(old, new)


def build(src_nb, dst_nb):
    nb = json.loads(Path(src_nb).read_text())
    cells = nb["cells"]

    val_ids = sorted(r["id"] for r in json.loads((ROOT / "eval/results/ab_base.json").read_text())["tasks"])
    setup = (HERE / "setup_cell.py").read_text()
    setup = setup.split('"""', 2)[2].lstrip("\n")          # drop the file docstring
    setup = (setup.replace("__VAL_IDS__", repr(val_ids))
                  .replace("__BASE_PROMPT__", repr(DEFAULT_SYSTEM_PROMPT))
                  .replace("__REACT_ADDENDUM__", repr((HERE / "react_addendum.md").read_text())))
    serve = (HERE / "serve_cell.py").read_text()
    metrics_src = (ROOT / "eval/trace_metrics.py").read_text()

    i_setup = find(cells, "USE_ADAPTER = True")
    cells[i_setup] = code(setup)
    cells[i_setup - 1] = md(
        "## A/B arm: same Gemma 4 26B A4B, harness prompt vs ReAct prompt\n"
        "Run the notebook **twice**: `PROMPT_ARM = 'base'` and `PROMPT_ARM = 'react'`. Both arms use the same "
        "model, tools, sampling, 28-call budget and the same 22 held-out val tasks as the E2B A/B. The only "
        "difference is the ReAct section appended to the system prompt (eval/react/react_addendum.md).\n\n"
        "Needs: GPU T4 x2 and **Internet ON** (llama.cpp and the GGUF are downloaded). No model input needed.\n")

    i_serve = find(cells, "VllmConfig(")
    cells[i_serve] = code(serve)
    cells[i_serve - 1] = md("## 4. Serve Gemma 4 26B A4B with llama.cpp (both T4s)\n")

    i_eval = find(cells, "evaluator = Evaluator(eval_config)")
    ev = "".join(cells[i_eval]["source"])
    ev = patch(ev, "    result = run_sync(\n", "    TASK_TAG.write_text(task.instance_id)   # tags this task's model calls in the trace\n"
                                              "    result = run_sync(\n")
    ev += ("\n\n# behaviour metrics from the proxy trace (loops, repeats, first edit, thoughts)\n"
           "TASK_TAG.write_text('')\n"
           "_ab_path = WORKING_DIR / f'ab_{ARM}.json'\n"
           "beh = run_metrics(str(TRACE_PATH), str(_ab_path))\n"
           "_ab = json.load(open(_ab_path))\n"
           "_ab['behaviour'], _ab['per_task_behaviour'] = beh['summary'], beh['per_task']\n"
           "json.dump(_ab, open(_ab_path, 'w'), indent=1)\n"
           "print(json.dumps(beh['summary'], indent=1))\n")
    cells[i_eval] = code(ev)

    metrics_cell = code("# eval/trace_metrics.py from the repo, written to disk and imported\n"
                        f"open('/kaggle/working/trace_metrics.py', 'w').write({metrics_src!r})\n"
                        "import sys\n"
                        "sys.path.insert(0, '/kaggle/working')\n"
                        "from trace_metrics import run as run_metrics, compare as compare_arms\n")
    cells.insert(i_eval, metrics_cell)

    cells.append(md("## Paired comparison (after both arms)\n"
                    "Attach the other arm's output as an input (or run both arms in this session); "
                    "this cell finds both `ab_26b_*.json` files and runs the paired sign tests.\n"))
    cells.append(code(
        "import glob\n"
        "found = {}\n"
        "for p in glob.glob('/kaggle/working/ab_26b_*.json') + glob.glob('/kaggle/input/**/ab_26b_*.json', recursive=True):\n"
        "    found.setdefault(Path(p).stem, p)\n"
        "if {'ab_26b_base', 'ab_26b_react'} <= set(found):\n"
        "    cmp = compare_arms(json.load(open(found['ab_26b_base'])), json.load(open(found['ab_26b_react'])))\n"
        "    json.dump(cmp, open('/kaggle/working/ab_26b_compare.json', 'w'), indent=1)\n"
        "    print(json.dumps(cmp, indent=1))\n"
        "else:\n"
        "    print('need both arms; found:', sorted(found))\n"))

    nb.setdefault("metadata", {})["title"] = "Gemma 4 26B ReAct A/B"
    Path(dst_nb).write_text(json.dumps(nb, indent=1))
    print(f"wrote {dst_nb}: {len(cells)} cells")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2])
