"""ReAct A/B setup cell (Gemma 4 26B A4B): writes the agent for one prompt arm.
Built into the notebook by eval/react/build_react_notebook.py; the __PLACEHOLDERS__ are
filled from the tested sources (sft_common.DEFAULT_SYSTEM_PROMPT, react_addendum.md and
the 22 held-out val ids in eval/results/ab_base.json)."""
# ===== A/B switch =====
PROMPT_ARM = 'react'      # run once with 'base' and once with 'react'

import json
assert PROMPT_ARM in ('base', 'react'), PROMPT_ARM

# Label only: the model is served by llama.cpp (next cell), not loaded by the harness.
MODEL_NAME = 'gemma-4-26b-a4b-it'
VAL_IDS = set(__VAL_IDS__)                 # same 22 held-out tasks as the E2B A/B
BASE_PROMPT = __BASE_PROMPT__              # the competition agent's prompt, unchanged
REACT_ADDENDUM = __REACT_ADDENDUM__        # appended in the react arm only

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
# no thinking_config: native thinking is switched off on the server in BOTH arms, so the
# only difference between arms is whether the prompt asks for written thoughts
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
except Exception as e:   # the competition's model allow-list does not include 26B; research run
    print('note: submission validator says:', str(e)[:300])
AGENT_DIR = OURS_DIR
ARM = f'26b_{PROMPT_ARM}'
print(f'ARM = {ARM} | held-out val tasks: {len(VAL_IDS)} | prompt chars: {len(FILES["prompts/system.md"])}')
