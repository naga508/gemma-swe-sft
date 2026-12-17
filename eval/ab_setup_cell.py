"""A/B setup cell for the competition starter notebook: insert before the vLLM cell.
See eval/README.md."""
# ===== A/B switch =====
USE_ADAPTER = True        # run once with True (adapter) and once with False (base)

import glob, json, zipfile
from adk_submission import validate_directory
from swegemma.config import build_submission_limits

# find the trained adapter among the inputs (zipped or not)
hits = glob.glob('/kaggle/input/**/coder_lora/adapter_model.safetensors', recursive=True)
if not hits:
    zips = glob.glob('/kaggle/input/**/coder_lora.zip', recursive=True)
    assert zips, 'Attach the training notebook output (it contains coder_lora.zip) as an input.'
    zipfile.ZipFile(zips[0]).extractall(WORKING_DIR / 'lora_src')
    hits = glob.glob(str(WORKING_DIR / 'lora_src' / '**' / 'adapter_model.safetensors'), recursive=True)
LORA_SRC = Path(hits[0]).parent
VAL_IDS = set(json.load(open(LORA_SRC / 'splits' / 'val_ids.json')))

# our agent (same files as the competition run)
OURS_DIR = WORKING_DIR / 'ours'
shutil.rmtree(OURS_DIR, ignore_errors=True)
FILES = {
'agent.yaml': '''name: coder
model: MODEL_PLACEHOLDER
ADAPTER_LINEinstruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config: !include configs/sampling.yaml
''',
'configs/sampling.yaml': '''temperature: 0.2
top_p: 0.95
max_output_tokens: 8192
thinking_config:
  thinking_budget: 256
  include_thoughts: true
''',
'eval_config.yaml': '''evaluation:
  timeout_seconds: 240
  max_tool_calls: 28
  max_time_minutes: 10
  max_turns: 80
''',
'prompts/system.md': '''You are an autonomous software engineer. Make the SMALLEST correct change to the source under `/workspace` so the hidden tests for this issue pass. The hidden tests were written from the issue text, so treat every exact name, message, type, and behaviour in the issue as the literal specification.

# Budget (hard)
About 28 tool calls and 10 minutes total. When either runs out the tree is graded as-is: an edit that exists scores even without `submit_patch`; an unedited tree always scores zero. You MUST have edited a source file by about call 12, even if it is a best guess — a wrong edit can be corrected, pure reading cannot score.

# Navigate with the shell, not semantic tools
Locate with `run_command`: `git grep -nF "exact_symbol"` for literal identifiers/messages; `git ls-files "*keyword*"` for paths; `sed -n 'A,Bp' path` to read a ~40-line range (or `read_file` for one region). Batch independent searches into one command; keep output short (~20 lines); never dump whole files or the repo tree. If the issue gives an exact path, go straight there. Do not rely on code-embedding/graph search — exact `git grep` is faster and correct.

# Find the right place
- Bug: find where the wrong behaviour is PRODUCED, not where it is observed; read one caller or test to learn the contract.
- Feature: copy the nearest sibling, including registration points (`__all__`, option lists, dispatch tables, imports).
- FastAPI/doc tasks: edit executable code under `docs_src/`.

# Edit minimally
`edit_file` with an `old_string` copied exactly from source, short and unique. On no-match/multi-match, read the region and retry smaller; after two failures use one `run_command` heredoc that asserts the text occurs exactly once before replacing. Never rewrite from memory. Fix the cause, not the symptom; do not special-case the issue's example. Keep signatures, defaults, backward compatibility; match surrounding style and error idioms; use the exact exception class and message from the issue; handle every edge case it names.

# Verify against tests, never against your own judgement
A patch that merely LOOKS right is how agents fail. Before submitting:
- Find the one relevant test file (`find tests -name "*keyword*.py"`), run only it, targeted: `timeout 150 python -m pytest <file> -x -q -k <keyword>` (or `python -m unittest tests.test_x`).
- The relevant test must PASS, and your change must not break a test that was already passing — if it could affect neighbours, run those too. Ignore pre-existing failures from missing fixtures/imports unrelated to your change.
- If nothing is runnable, `python -m py_compile` the edited file and one `python -c` check.
- Between two working fixes keep the SMALLER diff.
Never create, modify, or delete test files, and never run the whole suite (bare `pytest`); name one file and use `-k`.

# Submit
`git diff` -> only source changed, issue's literals present, no stray files/prints. Then `submit_patch`; confirm `patch_size>0` and `files_changed>0`. If 0, you have not edited — edit and submit again. End with a one-sentence summary.

# Stuck or ambiguous
Most-literal reading of the issue, then act — never stall. Several locations -> the one that produces the behaviour. Search empty -> try one other specific string, then edit your best candidate. Never conclude nothing needs changing.
''',
}
for rel, content in FILES.items():
    p = OURS_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    content = content.replace('MODEL_PLACEHOLDER', MODEL_NAME)
    content = content.replace('ADAPTER_LINE', 'adapter: coder_lora\n' if USE_ADAPTER else '')
    p.write_text(content, 'utf-8')

if USE_ADAPTER:
    dst = OURS_DIR / 'adapters' / 'coder_lora'
    dst.mkdir(parents=True)
    shutil.copy(LORA_SRC / 'adapter_model.safetensors', dst / 'adapter_model.safetensors')
    acfg = json.loads((LORA_SRC / 'adapter_config.json').read_text())
    # keep the training regex (language model only): a plain name list would also match the
    # vision tower's q_proj/k_proj/..., which PEFT cannot wrap
    acfg['base_model_name_or_path'] = MODEL_NAME
    (dst / 'adapter_config.json').write_text(json.dumps(acfg, indent=2))

validate_directory(OURS_DIR, limits=build_submission_limits()[0])
AGENT_DIR = OURS_DIR      # the vLLM cell and the evaluation cell below now use our agent
ARM = 'adapter' if USE_ADAPTER else 'base'
print(f'ARM = {ARM} | adapter from {LORA_SRC} | held-out val tasks: {len(VAL_IDS)}')
print((OURS_DIR / 'agent.yaml').read_text())
