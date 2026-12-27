"""Local Qwen2-VL LoRA training on the Aqua image/query/label Parquet splits.

Run with --help for options. No model uploads, experiment trackers or test-set reads.
The optimizer, RNGs and data signature are saved alongside each HF adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path


SYSTEM = """
你是一个无人机河面垃圾识别视觉模型。
你的任务是识别水面垃圾的类别、可见程度、植被关系、
缠绕迹象、外露边缘以及周围障碍物。

仅根据图片中可观察到的信息进行判断。
严格按照用户要求输出 JSON，不添加额外字段或解释。
"""
FIELDS = {"category", "visibility", "vegetation", "wrap_sign", "exposed_edge", "near_structure"}
IGNORE = -100


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory containing train.parquet and val.parquet")
    parser.add_argument("--model", type=Path, default=Path("base_model"), help="local Qwen2-VL-2B-Instruct directory")
    parser.add_argument("--out", type=Path, default=Path("runs/aqua_lora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=0, help="absolute update limit, 0 runs all epochs")
    parser.add_argument("--save-steps", type=int, default=100, help="extra interval beyond step 1, epoch ends and stop")
    parser.add_argument("--eval-steps", type=int, default=0, help="extra validation interval, 0 only at epoch end or stop")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--clip", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pixels", type=int, default=392 * 392, help="Qwen image area budget")
    parser.add_argument("--train-limit", type=int, default=0, help="first N train rows, 0 uses all")
    parser.add_argument("--val-limit", type=int, default=128, help="fixed seeded validation subsample, 0 uses all")
    parser.add_argument("--resume", help="latest or path to a local checkpoint-N produced by this script")
    parser.add_argument("--check-data", action="store_true", help="decode sample rows on CPU and exit before model loading")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum) <= 0 or args.lr <= 0 or args.clip <= 0:
        parser.error("epochs, batch-size, grad-accum, lr and clip must be positive")
    if min(args.max_steps, args.train_limit, args.val_limit, args.eval_steps, args.save_steps) < 0:
        parser.error("limits and intervals cannot be negative")
    if args.max_pixels < 56 * 56:
        parser.error("max-pixels must allow a 56 by 56 image")
    return args


def stratified_32(val, seed):
    """Diagnostic panel: eight six-field examples and four per class for category-only."""
    rng = random.Random(seed)
    classes = ("bottle", "cap", "foam", "polythene", "shoe", "wrapper")
    groups = {(n, key): [] for n in (1, 6) for key in classes}
    for idx, row in enumerate(val["label"].to_list()):
        obj = json.loads(row[0])
        groups[len(obj), obj["category"]].append(idx)
    # Include all six classes in Mini, then draw the remaining two without replacement.
    chosen = []
    extras = []
    for key in classes:
        pool = groups[6, key]
        if not pool or len(groups[1, key]) < 4:
            raise ValueError("Insufficient class coverage for --val-limit 32; use 0 for full validation")
        rng.shuffle(pool)
        chosen.append(pool[0])
        extras.extend(pool[1:])
        chosen.extend(rng.sample(groups[1, key], 4))
    chosen.extend(rng.sample(extras, 2))
    return val[sorted(chosen)]


def read_splits(args):
    import polars as pl
    files = [args.data / f"{s}.parquet" for s in ("train", "val")]
    if files[0].samefile(files[1]):
        raise ValueError("train and val must refer to separate files")
    columns = ["image", "query", "label"]
    train = pl.read_parquet(files[0], columns=columns, n_rows=args.train_limit or None)
    val = pl.read_parquet(files[1], columns=columns)
    if not len(train) or not len(val):
        raise ValueError("empty train or val split")
    if args.val_limit == 32 and len(val) >= 32:
        val = stratified_32(val, args.seed)
    elif 0 < args.val_limit < len(val):
        val = val[sorted(random.Random(args.seed).sample(range(len(val)), args.val_limit))]
    return train, val, files


def decode_row(table, idx):
    from PIL import Image
    row = table.row(idx, named=True)
    labels, query = row["label"], row["query"]
    if not isinstance(labels, list) or len(labels) != 1 or not isinstance(labels[0], str):
        raise ValueError(f"row {idx}: expected label=[JSON string]")
    answer = labels[0].strip()
    parsed = json.loads(answer)
    if (not isinstance(parsed, dict) or set(parsed) not in ({"category"}, FIELDS)
            or not all(isinstance(v, str) and v for v in parsed.values())):
        raise ValueError(f"row {idx}: expected category or all six Aqua fields")
    if not isinstance(query, str) or not query.strip() or "<|" in query or "<|" in answer:
        raise ValueError(f"row {idx}: invalid message")
    data = row["image"]
    if isinstance(data, dict):
        data = data.get("bytes")
    if not isinstance(data, bytes):
        raise ValueError(f"row {idx}: image must have embedded bytes")
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    return rgb, query, answer


def prompt(processor, query):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": query}]},
    ]
    if getattr(processor, "chat_template", None):
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if getattr(processor.tokenizer, "chat_template", None):
        return processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
            f"<|vision_start|><|image_pad|><|vision_end|>{query}<|im_end|>\n<|im_start|>assistant\n")


def collate(processor, table, indices, max_pixels):
    import torch
    images, queries, answers = zip(*(decode_row(table, i) for i in indices))
    tokenizer = processor.tokenizer
    # The processor expands each image placeholder before we calculate the loss mask.
    features = processor(
        text=[prompt(processor, q) for q in queries], images=list(images),
        return_tensors="pt", padding=True, add_special_tokens=False,
        images_kwargs={"max_pixels": max_pixels},
    )
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = tokenizer.pad_token_id
    if eos is None or pad is None or eos == tokenizer.unk_token_id:
        raise ValueError("Qwen tokenizer is missing the stop or pad token")
    prefixes = [row[valid.bool()] for row, valid in zip(features.input_ids, features.attention_mask)]
    targets = [torch.tensor(seq + [eos], dtype=torch.long)
               for seq in tokenizer(list(answers), add_special_tokens=False)["input_ids"]]
    length = max(len(pref) + len(tgt) for pref, tgt in zip(prefixes, targets))
    ids = torch.full((len(indices), length), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, IGNORE)
    for b, (pref, tgt) in enumerate(zip(prefixes, targets)):
        p, n = len(pref), len(pref) + len(tgt)
        count = int(features.image_grid_thw[b].prod()) // (processor.image_processor.merge_size ** 2)
        if count == 0 or int((pref == processor.image_token_id).sum()) != count:
            raise ValueError(f"row {indices[b]}: mismatched visual tokens")
        ids[b, :p] = pref
        ids[b, p:n] = tgt
        labels[b, p:n] = tgt
        mask[b, :n] = 1
    tensors = {"input_ids": ids, "attention_mask": mask,
               "pixel_values": features.pixel_values.to(dtype=torch.bfloat16),
               "image_grid_thw": features.image_grid_thw}
    return {k: t.to("cuda") for k, t in tensors.items()}, labels.to("cuda"), sum(map(len, targets))


def loss_sum(model, batch):
    import torch.nn.functional as F
    tensors, labels, ntokens = batch
    # Qwen2VL in Transformers 4.57 computes all vocabulary logits by default.
    # PEFT has injected q_proj/v_proj into this same backbone. Project only
    # states *preceding* a supervised answer token (including the stop token).
    base = model.get_base_model()
    states = base.model(**tensors, use_cache=False, return_dict=True).last_hidden_state
    shifted = labels[:, 1:]
    active = shifted.ne(IGNORE)
    logits = base.lm_head(states[:, :-1][active])
    return F.cross_entropy(logits.float(), shifted[active], reduction="sum"), ntokens


def load_model(args, resume):
    import torch
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    from peft import LoraConfig, PeftModel, get_peft_model
    processor = Qwen2VLProcessor.from_pretrained(str(args.model), local_files_only=True)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model.resolve()), local_files_only=True, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa", use_safetensors=True,
    )
    base.config.use_cache = False
    base.requires_grad_(False)
    if resume:
        model = PeftModel.from_pretrained(base, str(resume), is_trainable=True, local_files_only=True)
    else:
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                         target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Non-reentrant checkpointing works with frozen embeddings and avoids storing
    # a gradient for every vision patch. Keep LoRA master parameters in FP32.
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora_" not in name or "visual." in name:
                raise RuntimeError(f"unexpected trainable tensor {name}")
            param.data = param.data.float()
    model.train()
    base.visual.eval()
    return model, processor


def checkpoint_path(out, resume):
    checkpoints = [p for p in out.glob("checkpoint-*") if p.name[11:].isdigit()]
    latest = max(checkpoints, key=lambda p: int(p.name[11:]), default=None)
    if not resume:
        if latest or (out / "progress.jsonl").exists():
            raise FileExistsError("Choose a fresh --out directory or specify --resume latest")
        return None
    p = latest if resume == "latest" else Path(resume)
    if p is None or not (p / "training_state.pt").is_file():
        raise FileNotFoundError("training_state.pt is missing; choose a complete training checkpoint")
    if latest and p.resolve() != latest.resolve():
        raise ValueError("Resume an older checkpoint into a new --out to keep existing results intact")
    return p


def save(out, model, processor, optimizer, state, signature):
    import torch
    dest = out / f"checkpoint-{state['step']}"
    partial = out / f".{dest.name}.tmp-{os.getpid()}-{time.time_ns()}"
    partial.mkdir()
    model.save_pretrained(partial, safe_serialization=True, save_embedding_layers=False)
    processor.save_pretrained(partial)
    torch.save({"optimizer": optimizer.state_dict(), "state": state, "signature": signature,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
               partial / "training_state.pt")
    partial.rename(dest)
    return dest


def evaluate(args, model, processor, val):
    import torch
    model.eval()
    groups = {"mini": [], "category": []}
    for i, row in enumerate(val["label"].to_list()):
        groups["mini" if len(json.loads(row[0])) == 6 else "category"].append(i)
    totals, tokens, details = 0.0, 0, {}
    # Keep batches homogeneous so each loss is weighted by actual supervised tokens.
    with torch.no_grad():
        for name, indices in groups.items():
            hits = torch.zeros((), device="cuda", dtype=torch.float32)
            size = 0
            for j in range(0, len(indices), args.batch_size):
                batch = indices[j:j + args.batch_size]
                value, count = loss_sum(model, collate(processor, val, batch, args.max_pixels))
                hits += value
                size += count
            numerator = hits.item()
            totals += numerator
            tokens += size
            details[f"val_{name}_loss"] = round(numerator / size, 7) if size else None
            details[f"val_{name}_samples"] = len(indices)
            details[f"val_{name}_tokens"] = size
    model.train()
    model.get_base_model().visual.eval()
    avg = totals / tokens
    if not math.isfinite(avg):
        raise FloatingPointError("nonfinite validation loss")
    return avg, tokens, details


class ProgressPage:
    """Publish a small, self-contained file:// dashboard without reading model tensors."""

    def __init__(self, out):
        self.out = out
        self.history = deque(maxlen=6)
        self.settings, self.validation = {}, {}
        self.checkpoint = None

    def _record(self, item):
        event = item["event"]
        if event in ("start", "resume"):
            self.settings = item
            if event == "resume":
                # Discard any steps that were logged but not saved before a restart.
                self.history = deque((x for x in self.history if x["step"] <= item["step"]), maxlen=6)
                if self.validation.get("step", -1) > item["step"]:
                    self.validation = {}
        elif event == "train":
            self.history.append(item)
        elif event == "validation":
            self.validation = item
        if item.get("checkpoint"):
            self.checkpoint = Path(item["checkpoint"]).name

    def update(self, entry):
        temp = self.out / f".progress-{os.getpid()}.tmp"
        try:
            if entry["event"] == "resume":
                # One replay on resume, never a full log scan per optimizer step.
                with (self.out / "progress.jsonl").open(encoding="utf8") as f:
                    for line in f:
                        try:
                            self._record(json.loads(line))
                        except (ValueError, KeyError, TypeError):
                            continue
            else:
                self._record(entry)
            temp.write_text(self.render(entry), encoding="utf8")
            temp.replace(self.out / "progress.html")
        except Exception:
            # The JSONL log is authoritative. A locked/readonly HTML file on
            # Windows must never abort, retry or delay the next optimizer step.
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def render(self, entry):
        step, limit = entry["step"], entry["total_steps"]
        train = self.history[-1] if self.history else {}
        val, settings = self.validation, self.settings
        done = entry["event"] in {"complete", "already_complete"}
        when = datetime.fromisoformat(entry["time"])
        local = when.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
        status = "已完成" if done else "验证中" if entry["event"] == "validating" else "训练中"
        pct = min(100, step / limit * 100)
        loss = f"{train['loss']:.5f}" if train else "等待首步"
        vloss = f"{val['val_loss']:.5f}" if val else "尚未验证"
        vtitle = "分层抽样验证损失" if (val or settings).get("val_stratified") else "最近验证损失"
        vinfo = (f"第 {val['step']:,} 步 · {val['val_samples']:,} 条" if val
                 else f"计划验证 {settings['val_rows']:,} 条")
        ckpt = escape(self.checkpoint or "尚未保存")
        rows = "".join(
            f"<tr><td>{r['step']:,}</td><td>{r['epoch']:.4f}</td><td>{r['loss']:.5f}</td>"
            f"<td>{r['lr']:.2e}</td><td>{r['step_sec']:.2f}</td>"
            f"<td>{r['peak_allocated_mib'] / 1024:.2f}</td></tr>"
            for r in reversed(self.history)
        ) or '<tr><td colspan="6">等待第一次参数更新</td></tr>'
        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="10"><title>Aqua · 第 {step} 步</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:920px;padding:clamp(16px,4vw,40px);
background:#f2f6f7;color:#16333e;font:15px/1.6 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
header,footer{{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}}
h1{{font-size:24px;margin:4px 0}}h2{{font-size:16px}}small,footer,th{{color:#486573;font-size:13px}}
#status{{background:#d4f3e8;color:#005e50;padding:5px 14px;border-radius:22px}}
#status.paused{{background:#fff0c6;color:#814800}}#status.done{{background:#dce8ff;color:#243f8e}}
article,.stats>div{{background:#fff;border-radius:12px;padding:18px;border:1px solid #d8e3e8}}
article{{margin:16px 0;overflow:auto}}strong{{display:block;font-size:21px;overflow-wrap:anywhere}}
progress{{width:100%;height:13px;accent-color:#007e76}}.stats{{display:grid;gap:12px;
grid-template-columns:repeat(auto-fit,minmax(165px,1fr))}}table{{width:100%;white-space:nowrap;border-collapse:collapse}}
td,th{{padding:9px 7px;text-align:right;border-bottom:1px solid #e6eef0}}td:first-child,th:first-child{{text-align:left}}
</style></head><body><header><h1>Aqua · Qwen2-VL 微调</h1>
<b id="status" class="{'done' if done else ''}">{status}</b></header>
<small>北京时间 {local} 更新 · 每 10 秒自动刷新</small>
<article><header><strong>第 {step:,} / {limit:,} 步</strong><strong>{pct:.2f}%</strong></header>
<progress value="{min(step, limit)}" max="{limit}"></progress>
<small>训练集 {settings['train_rows']:,} 条 · 累计训练 {entry['samples']:,} 条次 · 每步最多 {settings['effective_batch']} 条</small></article>
<div class="stats">
<div>最近训练损失<strong>{loss}</strong><small>仅计算回答与结束标记</small></div>
<div>{vtitle}<strong>{vloss}</strong><small>{vinfo}</small></div>
<div>最近保存<strong>{ckpt}</strong><small>LoRA 权重与续训状态</small></div>
</div><article><h2>最近的参数更新</h2><table><thead><tr>
<th>步数</th><th>轮次</th><th>训练损失</th><th>学习率</th><th>秒 / 步</th><th>峰值显存 GiB</th>
</tr></thead><tbody>{rows}</tbody></table></article>
<footer><span>{escape(settings['device'])}</span><span id="age">详细记录见 progress.jsonl</span></footer>
<script>
function checkAge(){{
 const seconds = Math.max(0, Math.floor(Date.now()/1000) - {int(when.timestamp())});
 const status = document.getElementById('status');
 if (!status.classList.contains('done') && seconds >= 180) {{
   status.className = 'paused';
   status.textContent = '长时间无更新';
   document.getElementById('age').textContent = '已有 '+Math.floor(seconds/60)+' 分钟未写入新记录，请检查训练进程。';
 }}
}}
checkAge();setInterval(checkAge,1000);
</script></body></html>"""


def main():
    args = arguments()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print("Reading train and val from", args.data.resolve(), flush=True)
    train, val, files = read_splits(args)
    for split, table in [("train", train), ("val", val)]:
        for idx in sorted({0, len(table) // 2, len(table) - 1}):
            image, query, answer = decode_row(table, idx)
        print(f"{split}: {len(table)} rows, sampled image {image.size}, label {answer}", flush=True)
    if args.check_data:
        return

    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Missing local model: {args.model}/config.json")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = args.out.resolve()
    resume = checkpoint_path(out, args.resume)
    out.mkdir(parents=True, exist_ok=True)
    per_step = args.batch_size * args.grad_accum
    per_epoch = math.ceil(len(train) / per_step)
    planned = args.epochs * per_epoch
    limit = min(args.max_steps or planned, planned)
    signature = {k: getattr(args, k) for k in
                 ["batch_size", "grad_accum", "seed", "epochs", "lr", "clip", "train_limit", "max_pixels"]}
    for filename in [*files, args.model / "config.json"]:
        with filename.open("rb") as f:
            signature[filename.name] = hashlib.file_digest(f, "sha256").hexdigest()
    state = {"step": 0, "samples": 0, "answer_tokens": 0}
    panel = ProgressPage(out)

    def emit(event, **data):
        entry = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     event=event, **state, total_steps=limit, **data)
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        with (out / "progress.jsonl").open("a", encoding="utf8") as fp:
            fp.write(line + "\n")
        print(line, flush=True)
        panel.update(entry)

    print(f"Loading {args.model} on {torch.cuda.get_device_name(0)}; "
          f"{torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free, {limit} planned updates", flush=True)
    model, processor = load_model(args, resume)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    if resume:
        saved = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Training data, base config or hyperparameters changed since checkpoint")
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved

    stratified = args.val_limit == 32 and len(val) == 32
    emit("resume" if resume else "start", train_rows=len(train), val_rows=len(val), val_stratified=stratified,
         num_trainable=sum(p.numel() for p in params), device=torch.cuda.get_device_name(0),
         base=str(args.model.resolve()), signature=signature, effective_batch=per_step,
         checkpoint=str(resume) if resume else None)
    if state["step"] >= limit:
        emit("already_complete")
        return
    seconds, updates = 0.0, 0
    while state["step"] < limit:
        epoch, offset = divmod(state["step"], per_epoch)
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        for i in range(offset, per_epoch):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            indices = order[i * per_step:(i + 1) * per_step]
            optimizer.zero_grad(set_to_none=True)
            lr = args.lr * (1 - state["step"] / planned)
            optimizer.param_groups[0]["lr"] = lr
            loss_total = torch.zeros((), device="cuda", dtype=torch.float32)
            tokens = 0
            for m in range(0, len(indices), args.batch_size):
                sub = indices[m:m + args.batch_size]
                value, count = loss_sum(model, collate(processor, train, sub, args.max_pixels))
                value.backward()
                loss_total += value.detach()
                tokens += count
                del value
            avg = loss_total.item() / tokens
            if not math.isfinite(avg):
                raise FloatingPointError("nonfinite training loss")
            # Normalize by actual targets, including partial accumulation groups.
            for p in params:
                if p.grad is not None:
                    p.grad.div_(tokens)
            norm = torch.nn.utils.clip_grad_norm_(params, args.clip, error_if_nonfinite=True).item()
            if state["step"] == 0 and norm == 0:
                raise RuntimeError("zero LoRA gradient on the first optimizer step")
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            seconds += elapsed
            updates += 1
            state["step"] += 1
            state["samples"] += len(indices)
            state["answer_tokens"] += tokens
            step = state["step"]
            emit("train", epoch=round(epoch + (i + 1) / per_epoch, 5),
                 loss=round(avg, 7), grad_norm=round(norm, 7), lr=lr,
                 step_sec=round(elapsed, 3), samples_per_sec=round(len(indices) / elapsed, 3),
                 eta_train_sec=round((limit - step) * seconds / updates),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                 peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
            boundary = step == limit or i + 1 == per_epoch
            if step == 1 or boundary or (args.save_steps and step % args.save_steps == 0):
                path = save(out, model, processor, optimizer, state, signature)
                emit("saved", checkpoint=str(path))
            if boundary or (args.eval_steps and step % args.eval_steps == 0):
                emit("validating", val_samples=len(val))
                vloss, ntokens, details = evaluate(args, model, processor, val)
                emit("validation", val_loss=round(vloss, 7), val_samples=len(val), val_tokens=ntokens,
                     val_stratified=stratified, **details)
            if step == limit:
                emit("complete")
                return


if __name__ == "__main__":
    main()
