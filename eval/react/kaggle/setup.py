# Auto-generated from gemma_26b_react_ab.ipynb by build_kaggle_runfiles.py. Do not edit by hand.
# Exec'd from a Kaggle cell with: exec(open(this_file).read(), globals())

# ===== A/B switch =====
PROMPT_ARM = globals().get('PROMPT_ARM', 'react')   # set by the driver cell; defaults to react

import json
assert PROMPT_ARM in ('base', 'react'), PROMPT_ARM

# Label only: the model is served by llama.cpp (next cell), not loaded by the harness.
MODEL_NAME = 'qwen2.5-coder-32b-instruct'
VAL_IDS = set(['fastapi_11355', 'fastapi_14186', 'fastapi_14266', 'fastapi_14301', 'fastapi_14419', 'fastapi_15589', 'fastapi_15785', 'fastapi_5077', 'fastapi_9753', 'requests_7505', 'rich_2943', 'rich_3130', 'rich_3296', 'rich_3471', 'rich_3506', 'rich_3518', 'rich_3521', 'rich_3782', 'rich_3894', 'rich_3930', 'rich_3935', 'rich_4076'])                 # same 22 held-out tasks as the E2B A/B
BASE_PROMPT = 'You are an autonomous software engineer. Make the SMALLEST correct change to the source under `/workspace` so the hidden tests for this issue pass. The hidden tests were written from the issue text, so treat every exact name, message, type, and behaviour in the issue as the literal specification.\n\n# Budget (hard)\nAbout 28 tool calls and 10 minutes total. When either runs out the tree is graded as-is: an edit that exists scores even without `submit_patch`; an unedited tree always scores zero. You MUST have edited a source file by about call 12, even if it is a best guess — a wrong edit can be corrected, pure reading cannot score.\n\n# Navigate with the shell, not semantic tools\nLocate with `run_command`: `git grep -nF "exact_symbol"` for literal identifiers/messages; `git ls-files "*keyword*"` for paths; `sed -n \'A,Bp\' path` to read a ~40-line range (or `read_file` for one region). Batch independent searches into one command; keep output short (~20 lines); never dump whole files or the repo tree. If the issue gives an exact path, go straight there. Do not rely on code-embedding/graph search — exact `git grep` is faster and correct.\n\n# Find the right place\n- Bug: find where the wrong behaviour is PRODUCED, not where it is observed; read one caller or test to learn the contract.\n- Feature: copy the nearest sibling, including registration points (`__all__`, option lists, dispatch tables, imports).\n- FastAPI/doc tasks: edit executable code under `docs_src/`.\n\n# Edit minimally\n`edit_file` with an `old_string` copied exactly from source, short and unique. On no-match/multi-match, read the region and retry smaller; after two failures use one `run_command` heredoc that asserts the text occurs exactly once before replacing. Never rewrite from memory. Fix the cause, not the symptom; do not special-case the issue\'s example. Keep signatures, defaults, backward compatibility; match surrounding style and error idioms; use the exact exception class and message from the issue; handle every edge case it names.\n\n# Verify against tests, never against your own judgement\nA patch that merely LOOKS right is how agents fail. Before submitting:\n- Find the one relevant test file (`find tests -name "*keyword*.py"`), run only it, targeted: `timeout 150 python -m pytest <file> -x -q -k <keyword>` (or `python -m unittest tests.test_x`).\n- The relevant test must PASS, and your change must not break a test that was already passing — if it could affect neighbours, run those too. Ignore pre-existing failures from missing fixtures/imports unrelated to your change.\n- If nothing is runnable, `python -m py_compile` the edited file and one `python -c` check.\n- Between two working fixes keep the SMALLER diff.\nNever create, modify, or delete test files, and never run the whole suite (bare `pytest`); name one file and use `-k`.\n\n# Submit\n`git diff` -> only source changed, issue\'s literals present, no stray files/prints. Then `submit_patch`; confirm `patch_size>0` and `files_changed>0`. If 0, you have not edited — edit and submit again. End with a one-sentence summary.\n\n# Stuck or ambiguous\nMost-literal reading of the issue, then act — never stall. Several locations -> the one that produces the behaviour. Search empty -> try one other specific string, then edit your best candidate. Never conclude nothing needs changing.\n'              # the competition agent's prompt, unchanged
REACT_ADDENDUM = '\n# Think before every tool call (ReAct)\nBefore EACH tool call, write one short thought in exactly this form, then make the call:\n\nThought: [call N/28] Progress: <what the last result told you: a file:line, a symbol, an error, or "nothing new"> | Next: <the one subgoal of this call and why>\n\nRules for thoughts:\n- Progress must cite something NEW from the last tool result. Restating the plan or the issue is not progress.\n- Never repeat a tool call you already made with the same arguments. If a search came back empty, change the string or the scope.\n- If two calls in a row gave nothing new, change approach: edit your best candidate now.\n- By call 12 an edit must exist. Say so in Progress when you make it.\n- After an edit or a test run, say whether it worked and what that implies for the next step.\n\nExample (a different repo):\nThought: [call 1/28] Progress: issue says `parse_size("1.5k")` raises ValueError | Next: find where parse_size is defined.\n-> run_command: git grep -nF "def parse_size"\nThought: [call 2/28] Progress: defined at utils/units.py:41 | Next: read lines 30-70 to see how suffixes are handled.\n-> run_command: sed -n \'30,70p\' utils/units.py\nThought: [call 3/28] Progress: line 52 does int(num) before applying the suffix, so "1.5" fails | Next: change int(num) to float(num) and round at the end.\n-> edit_file utils/units.py ...\nThought: [call 4/28] Progress: edit applied | Next: run the one related test file.\n-> run_command: timeout 150 python -m pytest tests/test_units.py -x -q -k parse_size\n'        # appended in the react arm only

OURS_DIR = WORKING_DIR / 'ours'
shutil.rmtree(OURS_DIR, ignore_errors=True)
FILES = {
'agent.yaml': f'''name: coder
model: {MODEL_NAME}
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config: !include configs/sampling.yaml
''',
# no thinking_config: Qwen2.5-Coder has no native thinking mode, so in both arms the only
# difference is whether the prompt asks for written ReAct thoughts
'configs/sampling.yaml': '''temperature: 0.2
top_p: 0.95
max_output_tokens: 8192
''',
'eval_config.yaml': '''evaluation:
  timeout_seconds: 240
  max_tool_calls: 28
  max_time_minutes: 10
  max_turns: 80
''',
'prompts/system.md': BASE_PROMPT + (REACT_ADDENDUM if PROMPT_ARM == 'react' else ''),
}
for rel, content in FILES.items():
    p = OURS_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, 'utf-8')

try:
    from adk_submission import validate_directory
    from swegemma.config import build_submission_limits
    validate_directory(OURS_DIR, limits=build_submission_limits()[0])
except Exception as e:   # the competition's model allow-list does not include this model; research run
    print('note: submission validator says:', str(e)[:300])
AGENT_DIR = OURS_DIR
ARM = f'qwen32_{PROMPT_ARM}'
print(f'ARM = {ARM} | held-out val tasks: {len(VAL_IDS)} | prompt chars: {len(FILES["prompts/system.md"])}')
