# How SFT works here, on a toy example

**Supervised fine-tuning (SFT)** keeps training a pretrained model with the same
next-token loss used in pretraining, but on curated examples of the behaviour you want,
and it counts the loss only on the tokens the model should learn to *produce*.

## 1. A tiny dataset

Each training example is a conversation:

```json
{"messages": [
  {"role": "user",      "content": "Fix: add(2, 3) returns -1"},
  {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_command",
                         "arguments": {"command": "git grep -nF 'def add'"}}}]},
  {"role": "tool",      "content": "{\"stdout\": \"calc.py:1:def add(a, b):\"}"},
  {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "edit_file",
                         "arguments": {"filepath": "calc.py", "old_string": "return a - b",
                                       "new_string": "return a + b"}}}]},
  {"role": "tool",      "content": "{\"status\": \"ok\"}"},
  {"role": "assistant", "content": "Fixed add() to return a + b."}
]}
```

## 2. Render to one token sequence, with a mask

The tokenizer's chat template turns it into one string. Each token gets a label:

| segment | example text | trained? |
|---|---|---|
| user turn | `Fix: add(2, 3) returns -1` | no: the model only reads it |
| assistant turn | `run_command {"command": "git grep -nF 'def add'"}` | **yes** |
| tool result | `{"stdout": "calc.py:1:def add(a, b):"}` | no: the environment wrote it |
| assistant turn | `edit_file {... "new_string": "return a + b"}` | **yes** |
| tool result | `{"status": "ok"}` | no |
| assistant turn | `Fixed add() to return a + b.` + end-of-turn | **yes** |

Masked tokens get label `-100`, which PyTorch's cross-entropy ignores.

## 3. The loss

At every trained position the model predicts the next token, and the loss is
`-log p(correct token | everything before it)`, averaged over trained tokens only.
Gradient descent nudges the weights so that, given this context, the expert's next
action becomes more likely. The model never learns to *imitate the environment*
(tool outputs), only to *act* given what it sees.

## 4. LoRA: what actually changes

Instead of updating all of the model's billions of weights, LoRA freezes them and learns a small low-rank
update `W + (alpha/r)·B·A` for selected matrices (here: attention and MLP projections, rank 16).
That is a few tens of millions of trainable parameters, small enough for a free Kaggle
GPU, and saved as a small adapter file next to the unchanged base model.

## In this repo

- `synth_trajectories.py` / `collect_trajectories.py` produce `{messages, tools}` records like the one above.
- `train_lora.tokenize_with_mask()` builds the mask by rendering message prefixes,
  so it works with any chat template. `tests/test_mask.py` checks that only assistant
  turns are trained.
