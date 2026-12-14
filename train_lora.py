#!/usr/bin/env python3
"""QLoRA SFT of Gemma 4 E2B on agent trajectories (runs on a Kaggle GPU).

Inputs: one or more jsonl files of {messages, tools} records
  - data/sft_synth.jsonl    from synth_trajectories.py   (reference-patch demonstrations)
  - data/sft_rollouts.jsonl from collect_trajectories.py (real passing agent runs)
Real rollouts carry genuine test runs and reasoning, so they are repeated --rollout-weight times.

Design choices:
  * Rendering uses the tokenizer's own chat template with tools=..., so Gemma 4's native
    tool-call format is produced by Google's template, not hand-written.
  * Loss only on assistant tokens. Spans are found by rendering message prefixes, which
    works with any template and any TRL version (no {% generation %} tags needed).
  * Examples longer than --max-seq-len are DROPPED, not truncated: truncation would cut
    off the edit/submit steps, which are the most valuable tokens.
  * Kaggle T4/P100 GPUs have no bf16. Gemma is unstable in fp16, so on those GPUs the
    LoRA compute runs in fp32 over a 4-bit base (slower, stable). bf16 is used when available.

Usage (Kaggle, Internet ON for pip):
  python train_lora.py --sft data/sft_synth.jsonl data/sft_rollouts.jsonl --out adapters/coder_lora
  python train_lora.py --dry-run ...   # render + mask + length stats only, no training
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path


def find_base(explicit=None):
    """Locate Gemma 4 E2B instruction-tuned weights among attached Kaggle inputs.
    Prefers full-precision (bf16) weights over QAT/compressed checkpoints for training."""
    if explicit:
        return explicit
    cands = []
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg)
        low = d.lower()
        if "e2b" not in low or "adapter" in low:
            continue
        has_weights = glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))
        if not has_weights:
            continue
        compressed = any(k in low for k in ("qat", "w4a16", "awq", "gptq", "int4", "-ct"))
        cands.append((compressed, "it" not in low, len(d), d))
    if not cands:
        raise SystemExit("No Gemma 4 E2B weights found under /kaggle/input. Attach the model "
                         "(Add Input -> Models -> Gemma 4 -> Transformers, gemma-4-e2b-it) or pass --base-path.")
    cands.sort()
    if cands[0][0]:
        print("WARNING: only compressed/QAT weights found; prefer attaching the bf16 Transformers variant.")
    return cands[0][3]


def load_records(paths, rollout_weight, seed):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows:
            real = r.get("source", "rollout") != "synthetic"
            recs.extend([r] * (rollout_weight if real else 1))
        print(f"  {p}: {len(rows)} records")
    random.Random(seed).shuffle(recs)
    return recs


def clean_messages(msgs, keep_call_text=False):
    """Keep only keys chat templates expect; tool-call arguments as dicts (Gemma's template
    serializes them itself; a pre-serialized JSON string would get double-encoded).
    By default the text of tool-call turns is dropped: Gemma 4's template renders it AFTER
    the call, which would teach an act-then-explain pattern. Final answers are kept."""
    out = []
    for m in msgs:
        text = m.get("content") or ""
        if m["role"] == "assistant" and m.get("tool_calls") and not keep_call_text:
            text = ""
        c = {"role": m["role"], "content": text}
        if m.get("tool_calls"):
            c["tool_calls"] = []
            for tc in m["tool_calls"]:
                args = tc["function"]["arguments"]
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                c["tool_calls"].append({"id": tc.get("id"), "type": "function",
                                        "function": {"name": tc["function"]["name"], "arguments": args}})
        if m["role"] == "tool":
            c["tool_call_id"] = m.get("tool_call_id")
            if m.get("name"):
                c["name"] = m["name"]
        out.append(c)
    return out


def tokenize_with_mask(tok, msgs, tools):
    """input_ids + labels where only assistant-turn tokens are trained.
    For each assistant message i: span = render(msgs[:i+1]) minus render(msgs[:i], generation prompt).
    Returns (ids, labels, ok) where ok=False means the template is not prefix-consistent."""
    def render(ms, gen):
        return tok.apply_chat_template(ms, tools=tools, tokenize=False, add_generation_prompt=gen)

    full = render(msgs, False)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    ok = True
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        before = render(msgs[:i], True)
        upto = render(msgs[: i + 1], False)
        if not (full.startswith(upto) and upto.startswith(before)):
            ok = False
            continue
        a = len(tok(before, add_special_tokens=False)["input_ids"])
        b = len(tok(upto, add_special_tokens=False)["input_ids"])
        for j in range(a, min(b, len(ids))):
            labels[j] = ids[j]
    if not ok:                      # fall back to full-sequence loss for this example
        labels = list(ids)
    return ids, labels, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", nargs="+", default=["data/sft_synth.jsonl"])
    ap.add_argument("--base-path", help="dir with config.json + weights (default: auto-discover)")
    ap.add_argument("--out", default="adapters/coder_lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--keep-call-text", action="store_true", help="keep narration on tool-call turns")
    ap.add_argument("--rollout-weight", type=int, default=2, help="repeat real rollouts N times")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="render/mask/length stats only")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    base = find_base(args.base_path)
    print("base weights:", base)
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    recs = load_records(args.sft, args.rollout_weight, args.seed)
    data, too_long, fallback, lengths = [], 0, 0, []
    for r in recs:
        msgs = clean_messages(r["messages"], args.keep_call_text)
        ids, labels, ok = tokenize_with_mask(tok, msgs, r.get("tools"))
        lengths.append(len(ids))
        if len(ids) > args.max_seq_len:
            too_long += 1
            continue
        fallback += (not ok)
        data.append({"input_ids": ids, "labels": labels})
    lengths.sort()
    pct = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else 0
    print(f"examples: {len(data)} kept, {too_long} dropped > {args.max_seq_len} tokens; "
          f"length p50={pct(.5)} p90={pct(.9)} max={pct(1) if lengths else 0}")
    edges = [4096, 6144, 8192, 10240, 12288, 16384, 10 ** 9]
    hist, lo = [], 0
    for e in edges:
        n = sum(lo < L <= e for L in lengths)
        if n:
            hist.append(f"<={e if e < 10 ** 9 else 'inf'}: {n}")
        lo = e
    print("length histogram:", ", ".join(hist))
    trained = sum(sum(1 for x in d["labels"] if x != -100) for d in data)
    total = sum(len(d["input_ids"]) for d in data)
    print(f"assistant-token fraction: {trained / max(total, 1):.1%}"
          + (f"  (WARNING: {fallback} examples fell back to full-sequence loss; template not prefix-consistent)"
             if fallback else ""))
    if data:
        ex = data[0]
        shown = tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100][:400])
        print("---- first trained tokens of example 0 (should be assistant text / tool calls only) ----")
        print(shown[:1200])
    if args.dry_run or not data:
        return

    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute = torch.bfloat16 if bf16 else torch.float32
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}; "
          f"compute dtype {compute}")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, torch_dtype=compute,
                                                     device_map={"": 0}, attn_implementation="sdpa")
    except (ValueError, KeyError) as e:
        # Gemma 4 small models are multimodal checkpoints; text-only training can use the
        # image-text class and simply never pass images.
        print("AutoModelForCausalLM failed (", str(e)[:120], ") -> trying AutoModelForImageTextToText")
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(base, quantization_config=bnb, torch_dtype=compute,
                                                            device_map={"": 0}, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      # language-model projections only (regex keeps vision/audio towers frozen)
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                      if any("language_model" in n for n, _ in model.named_modules())
                      else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    pad = tok.pad_token_id

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    targs = TrainingArguments(
        output_dir="_train_tmp", num_train_epochs=args.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.05, logging_steps=5, save_strategy="no", bf16=bf16, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", remove_unused_columns=False, seed=args.seed, max_grad_norm=1.0)
    import torch.nn.functional as F

    class SelectiveLossTrainer(Trainer):
        """Computes logits only at trained positions. Gemma's ~262K-token vocabulary makes
        full logits for an 8K sequence ~8 GB in fp32, more than a T4 has to spare; only
        ~10-20% of positions are assistant tokens, so this cuts that memory 5-10x."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            # we return a per-example mean, so let Trainer divide by grad-accum steps
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            shift = labels[0, 1:]
            pos = (shift != -100).nonzero(as_tuple=True)[0]    # position p predicts token p+1
            fwd = {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]}
            try:
                out = model(**fwd, logits_to_keep=pos)
                logits = out.logits[0]
                if logits.shape[0] != pos.shape[0]:
                    raise ValueError("logits_to_keep ignored")
            except (TypeError, ValueError) as e:
                if not getattr(self, "_warned", False):
                    print("selective logits unavailable (", e, ") -> full logits; lower --max-seq-len if OOM")
                    self._warned = True
                out = model(**fwd)
                logits = out.logits[0, :-1][pos]
            loss = F.cross_entropy(logits.float(), shift[pos])
            return (loss, out) if return_outputs else loss

    trainer = SelectiveLossTrainer(model=model, args=targs, train_dataset=data, data_collator=collate)
    print(f"training on {len(data)} examples, rank={args.rank}, epochs={args.epochs}")
    trainer.train()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))           # adapter_config.json + adapter_model.safetensors
    tok.save_pretrained(str(out))
    print("saved adapter to", out)


if __name__ == "__main__":
    main()
