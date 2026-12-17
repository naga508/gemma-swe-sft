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
    ap.add_argument("--max-steps", type=int, default=-1, help="e.g. 2 for a smoke test of memory and speed")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
    if args.max_steps > 0:
        # smoke test on the LONGEST examples: if these fit in memory, the full run will too
        data = sorted(data, key=lambda d: len(d["input_ids"]), reverse=True)[: args.max_steps * args.grad_accum]
        print(f"smoke test: {len(data)} longest examples, up to {len(data[0]['input_ids'])} tokens")

    import inspect
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    n_gpu = torch.cuda.device_count()
    # is_bf16_supported() is True on T4 (sm75) because PyTorch can EMULATE bf16; only
    # Ampere (sm80) and newer have it in hardware. Gemma is unstable in fp16, so older
    # GPUs compute in fp32.
    bf16 = n_gpu > 0 and torch.cuda.get_device_capability(0)[0] >= 8
    compute = torch.bfloat16 if bf16 else torch.float32
    print(f"GPUs: {n_gpu} x {torch.cuda.get_device_name(0) if n_gpu else 'none'}; compute dtype {compute}")

    # Text-only training: drop the audio/vision encoders before building the model. They
    # are never used here, cost memory, and the audio encoder has no SDPA attention.
    cfg = AutoConfig.from_pretrained(base)
    dropped = [k for k in ("audio_config", "vision_config") if getattr(cfg, k, None) is not None]
    for k in dropped:
        setattr(cfg, k, None)
    print("dropped encoders:", dropped or "none")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
    load = dict(config=cfg, quantization_config=bnb, dtype=compute, attn_implementation="sdpa",
                device_map={"": 0})
    model = None
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        for attn in ("sdpa", "eager"):
            try:
                import transformers
                cls = getattr(transformers, cls_name)
                model = cls.from_pretrained(base, **dict(load, attn_implementation=attn))
                print(f"loaded with {cls_name}, attention={attn}")
                break
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                print(f"{cls_name}/{attn} failed: {str(e)[:160]}")
        if model is not None:
            break
    if model is None:
        raise SystemExit("could not load the model; send the messages above")
    for i in range(n_gpu):
        print(f"  cuda:{i} memory after load: {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB")

    # E2B's per-layer embedding table is ~2.3B unquantized parameters (~9 GB in fp32),
    # most of what is on the GPU. It is a frozen lookup table, so keep it in CPU RAM:
    # look rows up on the CPU and send only those rows to the GPU. The table is held as a
    # plain attribute, not a parameter, so Trainer's model.to(device) cannot move it back.
    # The input embedding stays on the GPU because the output layer shares its weights.
    import torch.nn.functional as F

    class CpuEmbedding(torch.nn.Module):
        def __init__(self, emb):
            super().__init__()
            self._table = emb.weight.detach().to("cpu")          # unregistered: never moved
            scale = getattr(emb, "embed_scale", None)             # Gemma's scaled embedding
            self._scale = float(scale) if scale is not None else 1.0
            self.padding_idx = emb.padding_idx

        @property
        def weight(self):
            return self._table

        def forward(self, ids):
            out = F.embedding(ids.to("cpu"), self._table, self.padding_idx)
            if self._scale != 1.0:
                out = out * self._scale
            return out.to(ids.device)

    inp = model.get_input_embeddings()
    moved = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Embedding) and mod is not inp and mod.weight.numel() > 2e8:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, CpuEmbedding(mod))
            moved.append(f"{name} ({mod.weight.numel() / 1e9:.2f}B params)")
            del mod
    torch.cuda.empty_cache()
    print("lookup tables moved to CPU:", moved or "none")
    print(f"  cuda:0 memory now: {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB")

    # Instead of prepare_model_for_kbit_training (which upcasts EVERY unquantized weight
    # to fp32, ~10 GB for E2B's embedding tables): checkpointing + input grads only.
    model.config.use_cache = False
    ckpt = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
    try:
        ckpt(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:          # newer API may take no kwargs
        ckpt()
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      # language-model projections only
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                      if any("language_model" in n for n, _ in model.named_modules())
                      else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    if not bf16:   # LoRA weights train in fp32 on pre-Ampere GPUs
        for n, p_ in model.named_parameters():
            if p_.requires_grad:
                p_.data = p_.data.float()
    # multimodal Gemma classes may require token_type_ids while training (all text = 0)
    fwd_params = inspect.signature(model.get_base_model().forward).parameters
    needs_tt = "token_type_ids" in fwd_params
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

    import math
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(len(data) * args.epochs / args.grad_accum)
    warmup = max(1, round(0.05 * total_steps)) if args.max_steps <= 0 else 0
    targ_kwargs = dict(
        output_dir="_train_tmp", num_train_epochs=args.epochs, max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=warmup, logging_steps=5 if args.max_steps <= 0 else 1, save_strategy="no",
        bf16=bf16, fp16=False, report_to="none", remove_unused_columns=False, seed=args.seed,
        max_grad_norm=1.0)
    # TrainingArguments changes between major versions (transformers 5 removed warmup_ratio);
    # pass only what this version accepts and say what was skipped.
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    skipped = sorted(k for k in targ_kwargs if k not in accepted)
    if skipped:
        print("TrainingArguments: this transformers version does not accept", skipped)
    targs = TrainingArguments(**{k: v for k, v in targ_kwargs.items() if k in accepted})
    print(f"planned optimizer steps (estimate): {total_steps}, warmup steps: {warmup}")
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
            # positions p whose next token p+1 is trained; a CPU index tensor works even
            # when the model is split across GPUs
            pos = (shift != -100).nonzero(as_tuple=True)[0].cpu()
            fwd = {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]}
            if needs_tt:
                fwd["token_type_ids"] = torch.zeros_like(inputs["input_ids"])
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
                logits = out.logits[0, :-1][pos.to(out.logits.device)]
            target = shift[pos.to(shift.device)].to(logits.device)
            loss = F.cross_entropy(logits.float(), target)
            return (loss, out) if return_outputs else loss

    trainer = SelectiveLossTrainer(model=model, args=targs, train_dataset=data, data_collator=collate)
    print(f"training on {len(data)} examples, rank={args.rank}, epochs={args.epochs}")
    import time
    t0 = time.time()
    result = trainer.train()
    secs = time.time() - t0
    print(f"optimizer steps actually run: {trainer.state.global_step}")
    for i in range(n_gpu):
        print(f"  cuda:{i} peak memory: {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GiB")
    if args.max_steps > 0:
        per_step = secs / args.max_steps
        full = per_step * len(data) * args.epochs / args.grad_accum
        loss = result.training_loss
        if loss != loss:
            raise SystemExit("SMOKE TEST FAILED: loss is NaN")
        print(f"loss over {args.max_steps} steps: {loss:.3f} (expect roughly 0.3-2 at the start)")
        print(f"SMOKE TEST OK: {per_step:.0f} s/step -> full run ~{full / 3600:.1f} h "
              f"({len(data)} examples, {args.epochs} epochs, grad_accum {args.grad_accum})")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))           # adapter_config.json + adapter_model.safetensors
    # loss / learning-rate history, so results don't depend on scrolling through logs
    with open(out / "training_log.json", "w") as f:
        json.dump({"args": vars(args), "examples": len(data), "log_history": trainer.state.log_history}, f, indent=1)
    print("final train loss:", next((h.get("train_loss") for h in reversed(trainer.state.log_history) if "train_loss" in h), None))
    tok.save_pretrained(str(out))
    print("saved adapter to", out)


if __name__ == "__main__":
    main()
