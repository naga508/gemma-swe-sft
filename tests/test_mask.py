"""Check train_lora.tokenize_with_mask with a fake Gemma-style template + char tokenizer:
only assistant turns (incl. tool calls and end-of-turn) are trained; system/user/tool are masked."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_lora import tokenize_with_mask, clean_messages

class FakeTok:
    def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False):
        s = "<bos>"
        if tools: s += "<tools>" + ",".join(t["function"]["name"] for t in tools) + "</tools>"
        for m in msgs:
            role = {"assistant": "model"}.get(m["role"], m["role"])
            body = m["content"]
            for tc in m.get("tool_calls") or []:
                body += "<call>" + tc["function"]["name"] + json.dumps(tc["function"]["arguments"]) + "</call>"
            s += f"<start_of_turn>{role}\n{body}<end_of_turn>\n"
        if add_generation_prompt: s += "<start_of_turn>model\n"
        return s
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}
    def decode(self, ids): return "".join(map(chr, ids))

rec = json.loads(open(sys.argv[1]).readline())
msgs = clean_messages(rec["messages"])
assert isinstance(msgs[2]["tool_calls"][0]["function"]["arguments"], dict), "args must be dicts for the template"
tok = FakeTok()
ids, labels, ok = tokenize_with_mask(tok, msgs, rec["tools"])
assert ok
trained = tok.decode([i for i, l in zip(ids, labels) if l != -100])
masked = tok.decode([i for i, l in zip(ids, labels) if l == -100])
assert "Make the SMALLEST correct change" in masked and "Problem Statement" in masked     # system, user masked
assert '"status": "ok"' in masked and '"status": "ok"' not in trained                       # tool results masked
assert "<call>edit_file" in trained and "<call>submit_patch" in trained                     # tool calls trained
assert trained.count("<end_of_turn>") == sum(m["role"] == "assistant" for m in msgs)        # learns to stop
assert "<start_of_turn>model" not in trained                                                # prompt header masked
call_text = [m["content"] for m in rec["messages"] if m["role"] == "assistant" and m.get("tool_calls") and m["content"]]
assert call_text and not any(t in trained for t in call_text), "tool-call narration should be dropped"
assert rec["messages"][-1]["content"] in trained, "final answer must be trained"
print(f"MASK OK: {len(ids)} tokens, {sum(l != -100 for l in labels)} trained ({sum(l != -100 for l in labels)/len(ids):.1%})")
print("trained text starts:", trained[:160].replace("\n", "\\n"))
