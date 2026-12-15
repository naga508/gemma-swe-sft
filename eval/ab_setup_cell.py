"""A/B setup cell for the competition starter notebook (insert after its dataset cell).
See eval/README.md."""
# ===== A/B switch =====
USE_ADAPTER = True        # run once with False (base) and once with True (adapter)

import glob, json, zipfile, shutil, yaml

# 1) find the trained adapter among the inputs (zipped or not)
hits = glob.glob('/kaggle/input/**/coder_lora/adapter_model.safetensors', recursive=True)
if not hits:
    zips = glob.glob('/kaggle/input/**/coder_lora.zip', recursive=True)
    assert zips, 'Attach the training notebook output (or a dataset with coder_lora.zip) as an input.'
    zipfile.ZipFile(zips[0]).extractall(WORKING_DIR / 'lora_src')
    hits = glob.glob(str(WORKING_DIR / 'lora_src' / '**' / 'adapter_model.safetensors'), recursive=True)
LORA_SRC = Path(hits[0]).parent
VAL_IDS = set(json.load(open(LORA_SRC / 'splits' / 'val_ids.json')))
print('adapter:', LORA_SRC, '| held-out val tasks:', len(VAL_IDS))

# 2) identical agent config in both arms: the system prompt the adapter was trained with
SYSTEM_PROMPT = 'You are an autonomous software engineer. Make the SMALLEST correct change to the source under `/workspace` so the hidden tests for this issue pass. The hidden tests were written from the issue text, so treat every exact name, message, type, and behaviour in the issue as the literal specification.\n\n# Budget (hard)\nAbout 28 tool calls and 10 minutes total. When either runs out the tree is graded as-is: an edit that exists scores even without `submit_patch`; an unedited tree always scores zero. You MUST have edited a source file by about call 12, even if it is a best guess — a wrong edit can be corrected, pure reading cannot score.\n\n# Navigate with the shell, not semantic tools\nLocate with `run_command`: `git grep -nF "exact_symbol"` for literal identifiers/messages; `git ls-files "*keyword*"` for paths; `sed -n \'A,Bp\' path` to read a ~40-line range (or `read_file` for one region). Batch independent searches into one command; keep output short (~20 lines); never dump whole files or the repo tree. If the issue gives an exact path, go straight there. Do not rely on code-embedding/graph search — exact `git grep` is faster and correct.\n\n# Find the right place\n- Bug: find where the wrong behaviour is PRODUCED, not where it is observed; read one caller or test to learn the contract.\n- Feature: copy the nearest sibling, including registration points (`__all__`, option lists, dispatch tables, imports).\n- FastAPI/doc tasks: edit executable code under `docs_src/`.\n\n# Edit minimally\n`edit_file` with an `old_string` copied exactly from source, short and unique. On no-match/multi-match, read the region and retry smaller; after two failures use one `run_command` heredoc that asserts the text occurs exactly once before replacing. Never rewrite from memory. Fix the cause, not the symptom; do not special-case the issue\'s example. Keep signatures, defaults, backward compatibility; match surrounding style and error idioms; use the exact exception class and message from the issue; handle every edge case it names.\n\n# Verify against tests, never against your own judgement\nA patch that merely LOOKS right is how agents fail. Before submitting:\n- Find the one relevant test file (`find tests -name "*keyword*.py"`), run only it, targeted: `timeout 150 python -m pytest <file> -x -q -k <keyword>` (or `python -m unittest tests.test_x`).\n- The relevant test must PASS, and your change must not break a test that was already passing — if it could affect neighbours, run those too. Ignore pre-existing failures from missing fixtures/imports unrelated to your change.\n- If nothing is runnable, `python -m py_compile` the edited file and one `python -c` check.\n- Between two working fixes keep the SMALLER diff.\nNever create, modify, or delete test files, and never run the whole suite (bare `pytest`); name one file and use `-k`.\n\n# Submit\n`git diff` -> only source changed, issue\'s literals present, no stray files/prints. Then `submit_patch`; confirm `patch_size>0` and `files_changed>0`. If 0, you have not edited — edit and submit again. End with a one-sentence summary.\n\n# Stuck or ambiguous\nMost-literal reading of the issue, then act — never stall. Several locations -> the one that produces the behaviour. Search empty -> try one other specific string, then edit your best candidate. Never conclude nothing needs changing.\n'
agent_yaml = AGENT_DIR / 'agent.yaml'
cfg = yaml.safe_load(agent_yaml.read_text(encoding='utf-8'))
print('agent.yaml keys before:', list(cfg))
cfg['instruction'] = SYSTEM_PROMPT
cfg.pop('adapter', None)

# 3) the only difference between arms: the adapter
shutil.rmtree(AGENT_DIR / 'adapters', ignore_errors=True)
if USE_ADAPTER:
    dst = AGENT_DIR / 'adapters' / 'coder_lora'
    dst.mkdir(parents=True)
    shutil.copy(LORA_SRC / 'adapter_model.safetensors', dst / 'adapter_model.safetensors')
    acfg = json.loads((LORA_SRC / 'adapter_config.json').read_text())
    # plain module list (equivalent to the training regex; the weights only cover the language model)
    acfg['target_modules'] = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    acfg['base_model_name_or_path'] = MODEL_NAME
    (dst / 'adapter_config.json').write_text(json.dumps(acfg, indent=2))
    cfg['adapter'] = 'coder_lora'
agent_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
ARM = 'adapter' if USE_ADAPTER else 'base'
print(f'ARM = {ARM}; model = {cfg.get("model")}; adapter = {cfg.get("adapter")}')
