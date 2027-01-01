# Full ReAct A/B batch driver (Qwen2.5-Coder-32B arm), for a headless Kaggle "Save & Run All (Commit)".
# Runs both arms end to end and then the paired comparison:
#   base arm   -> ab_qwen32_base.json  + traces_qwen32_base.jsonl
#   react arm  -> ab_qwen32_react.json + traces_qwen32_react.jsonl
#   compare    -> paired sign tests + behaviour deltas (printed + ab_compare.json)
#
# Expects two globals, set by the clone cell that runs before this script:
#   K          : '<repo>/eval/react/kaggle'   (directory of the run files)
#   MAX_TASKS  : int subset (12 for this dense 32B run, so 2 arms + the one-time llama.cpp
#                build fit under the 12h GPU cap), or None for the full 22-task val split
#
# Serving is built once (first serve.py call); for the second arm serve.py skips the
# ~80-min CUDA build and the GGUF download (both cached in /tmp) and just relaunches
# llama-server + the logging proxy with the new ARM, so each arm's model calls are
# logged to its own traces_<ARM>.jsonl. Everything else (model, quant, sampling,
# native-thinking-off, tool/time budget) is identical across arms by construction, so
# the only variable is whether the system prompt asks for written ReAct thoughts.

import time as _time

globals().setdefault('MAX_TASKS', None)   # full run unless the clone cell set a subset
assert 'K' in globals(), "clone cell must define K = '<repo>/eval/react/kaggle'"

_t0 = _time.time()
for _arm in ('base', 'react'):
    PROMPT_ARM = _arm
    print(f'\n{"=" * 70}\n===== ARM: {_arm}  (elapsed {(_time.time() - _t0) / 60:.1f} min) =====\n{"=" * 70}')
    exec(open(f'{K}/setup.py').read(), globals())      # writes the arm's agent + prompt
    exec(open(f'{K}/serve.py').read(), globals())      # builds once, then re-serves per arm
    exec(open(f'{K}/evaluate.py').read(), globals())   # runs the arm + behaviour metrics

print(f'\n{"=" * 70}\n===== COMPARE  (total {(_time.time() - _t0) / 60:.1f} min) =====\n{"=" * 70}')
exec(open(f'{K}/compare.py').read(), globals())        # paired sign tests + behaviour deltas
