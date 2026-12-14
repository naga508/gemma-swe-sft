"""Shared pieces for building SFT data in the exact shape the agent sees at inference.

Every training example must look like what the harness actually feeds the model:
  system  = the agent's instruction (prompts/system.md)
  user    = the harness's opening prompt (build_agent_prompt)
  then assistant tool calls / tool results, ending with a short summary.
Training on a different prompt shape than inference wastes most of the data.
"""
import json
import os
from pathlib import Path

# The v2 system prompt (same text as agent/prompts/system.md). Override with --system-prompt.
DEFAULT_SYSTEM_PROMPT = """You are an autonomous software engineer. Make the SMALLEST correct change to the source under `/workspace` so the hidden tests for this issue pass. The hidden tests were written from the issue text, so treat every exact name, message, type, and behaviour in the issue as the literal specification.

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
"""

# Tool schemas matching the harness tools the agent declares.
TOOLS = [
    {"type": "function", "function": {"name": "run_command",
        "description": "Execute a shell command in /bin/bash -c inside /workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file",
        "description": "Read a file from /workspace with 1-indexed inclusive line slicing.",
        "parameters": {"type": "object", "properties": {"filepath": {"type": "string"},
            "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["filepath"]}}},
    {"type": "function", "function": {"name": "edit_file",
        "description": "Replace old_string with new_string in an existing file inside /workspace.",
        "parameters": {"type": "object", "properties": {"filepath": {"type": "string"},
            "old_string": {"type": "string"}, "new_string": {"type": "string"},
            "allow_multiple": {"type": "boolean"}}, "required": ["filepath", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "write_file",
        "description": "Create or overwrite a file at /workspace/<filepath>.",
        "parameters": {"type": "object", "properties": {"filepath": {"type": "string"},
            "content": {"type": "string"}}, "required": ["filepath", "content"]}}},
    {"type": "function", "function": {"name": "get_status",
        "description": "Return live budget consumption and patch status.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "submit_patch",
        "description": "Capture the current git diff of /workspace as the submitted patch.",
        "parameters": {"type": "object", "properties": {}}}},
]

MAX_STDOUT = 5000  # harness truncates command / diff output at 5000 chars


def load_system_prompt(path=None):
    if path and Path(path).exists():
        return Path(path).read_text(encoding="utf-8")
    return DEFAULT_SYSTEM_PROMPT


def workspace_layout(repo_root, limit=200):
    """Approximate the harness's workspace listing: find . -mindepth 1 -maxdepth 3,
    no hidden entries / caches / egg-info, bulk dirs pruned below depth 1."""
    prune = {"docs", "docs_src", "tests", "examples", "benchmarks"}
    root = Path(repo_root)
    out, queue = [], [(root, 1)]          # (directory, depth of its children)
    while queue and len(out) < limit:
        d, depth = queue.pop(0)          # breadth-first
        try:
            children = sorted(d.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for c in children:
            name = c.name
            if name.startswith(".") or name == "__pycache__" or name.endswith((".egg-info", ".pyc")):
                continue
            out.append("./" + str(c.relative_to(root)))
            if len(out) >= limit:
                break
            # bulk dirs are listed but not expanded
            if c.is_dir() and depth < 3 and name not in prune:
                queue.append((c, depth + 1))
    return "\n".join(sorted(out))


def build_user_prompt(repo, problem_statement, hints="", layout="",
                      minutes=10.0, tool_calls=28, turns=80, timeout=240):
    """Approximation of the harness's build_agent_prompt(). For best fidelity, replace
    this with the exact opening user message copied from a real trace (--inspect)."""
    parts = [f"You are evaluating a software engineering task for repository {repo}.\n\n"
             f"Problem Statement:\n{problem_statement.strip()}"]
    if hints and hints.strip():
        parts.append(f"## Hints:\n{hints.strip()}")
    parts.append("## Task Budget (Session terminates when any budget is exhausted)\n"
                 f"- Time allowance: {minutes:.1f} minutes\n"
                 f"- Tool calls allowance: {tool_calls} calls\n"
                 f"- Max loop iterations: {turns} turns")
    parts.append("## Execution Environment Rules\n"
                 f"- Single command timeout: {timeout} seconds (commands exceeding this fail without ending the session)\n"
                 "- Command output limit: 5000 characters\n"
                 "- File view limit: 150 lines per read_file call\n"
                 "- File character limit: 10000 characters per read_file call\n"
                 "- Environment is offline (no network/PyPI access). All repository and test dependencies "
                 "are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.")
    parts.append("## Instructions\n"
                 "0. Work strictly under /workspace.\n"
                 "1. Inspect the existing code and conventions before editing.\n"
                 "2. Make the change that resolves the problem statement.\n"
                 "3. Verify your implementation using targeted tests or inline assertions before submitting.\n"
                 "4. Call submit_patch once your change is complete and verified.\n"
                 "5. Finish with a short final text response.")
    if layout:
        parts.append(f"## Workspace Layout\n{layout}")
    return "\n\n".join(parts)


def cmd_result(stdout, stderr="", exit_code=0):
    """Shape a run_command observation like the harness does."""
    stdout, stderr = stdout[:MAX_STDOUT], stderr[:MAX_STDOUT]
    if exit_code == 0:
        return json.dumps({"status": "ok", "stdout": stdout, "stderr": stderr, "exit_code": 0})
    return json.dumps({"status": "error", "error_type": "CommandError",
                       "error_message": f"Command exited with code {exit_code}",
                       "details": {"stdout": stdout, "stderr": stderr, "exit_code": exit_code}})


def tool_call(call_id, name, args):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
