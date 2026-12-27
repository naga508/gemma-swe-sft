
# Think before every tool call (ReAct)
Before EACH tool call, write one short thought in exactly this form, then make the call:

Thought: [call N/28] Progress: <what the last result told you: a file:line, a symbol, an error, or "nothing new"> | Next: <the one subgoal of this call and why>

Rules for thoughts:
- Progress must cite something NEW from the last tool result. Restating the plan or the issue is not progress.
- Never repeat a tool call you already made with the same arguments. If a search came back empty, change the string or the scope.
- If two calls in a row gave nothing new, change approach: edit your best candidate now.
- By call 12 an edit must exist. Say so in Progress when you make it.
- After an edit or a test run, say whether it worked and what that implies for the next step.

Example (a different repo):
Thought: [call 1/28] Progress: issue says `parse_size("1.5k")` raises ValueError | Next: find where parse_size is defined.
-> run_command: git grep -nF "def parse_size"
Thought: [call 2/28] Progress: defined at utils/units.py:41 | Next: read lines 30-70 to see how suffixes are handled.
-> run_command: sed -n '30,70p' utils/units.py
Thought: [call 3/28] Progress: line 52 does int(num) before applying the suffix, so "1.5" fails | Next: change int(num) to float(num) and round at the end.
-> edit_file utils/units.py ...
Thought: [call 4/28] Progress: edit applied | Next: run the one related test file.
-> run_command: timeout 150 python -m pytest tests/test_units.py -x -q -k parse_size
