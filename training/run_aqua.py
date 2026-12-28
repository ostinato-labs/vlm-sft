"""准备并运行 Aqua 的 Qwen2-VL-2B LoRA 微调。所有相对路径均从当前目录解析。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

TRAINER = Path(__file__).resolve().with_name("train_vlm.py")
SETTINGS = dict(batch_size=4, grad_accum=2, seed=42, epochs=3,
                lr=2e-4, clip=0.3, train_limit=0, max_pixels=392**2)
REPO = "Qwen/Qwen2-VL-2B-Instruct"
INDEX = "model.safetensors.index.json"
SHARDS = [f"model-{n:05d}-of-00002.safetensors" for n in (1, 2)]
WEIGHT_HASHES = {
    SHARDS[0]: "994ac2b03f97de8bc647d0fe5eba2e4b632b3e28dc03574c29bdfc36cf47e1b9",
    SHARDS[1]: "92540d8353c8d226a589a3b179bdb33851c970ee2cc2ac7ba035f79425e7b833",
}
CONFIGS = ["config.json", "preprocessor_config.json", "tokenizer_config.json",
           "chat_template.json", "generation_config.json", INDEX]
LARGE = ["tokenizer.json", *SHARDS]
SPECIAL = {
    "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
    "<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|vision_pad|>": 151654,
    "<|image_pad|>": 151655, "<|video_pad|>": 151656,
}


def say(*args):
    print(*args, flush=True)


def add_paths(parser):
    parser.add_argument("--model", type=Path, default=Path("base_model"), help="基座模型目录")
    parser.add_argument("--data", type=Path, default=Path("data/aqua"), help="Aqua Parquet 目录")
    parser.add_argument("--out", type=Path, default=Path("runs/formal_b4"), help="训练输出目录")


def check_packages():
    required = ["torch", "torchvision", "transformers", "tokenizers", "safetensors",
                "polars", "pillow", "numpy", "huggingface_hub", "accelerate", "peft"]
    missing = []
    for name in required:
        try:
            version(name)
        except PackageNotFoundError:
            missing.append(name)
    if missing:
        raise ImportError("当前 Python 环境缺少训练依赖：" + "、".join(missing))


def check_data(data):
    if not TRAINER.is_file():
        raise FileNotFoundError("未找到 train_vlm.py")
    import polars as pl
    if (data / "train.parquet").samefile(data / "val.parquet"):
        raise ValueError("训练集和验证集不能使用同一个文件。")
    quality = data / "_metadata/quality.json"
    info = json.loads(quality.read_text("utf-8"))["splits"] if quality.is_file() else {}
    for split in ("train", "val"):
        path = data / (split + ".parquet")
        table = pl.scan_parquet(path)
        if not {"image", "query", "label"}.issubset(table.collect_schema().names()):
            raise ValueError(f"{path} 缺少训练字段")
        n = table.select(pl.len()).collect().item()
        if not n or (split in info and
                     (n != info[split]["rows"] or path.stat().st_size != info[split]["bytes"])):
            raise ValueError(f"{path} 样本数或文件长度与质量报告不符")
        if split == "train":
            train_rows = n
        say("训练集" if split == "train" else "验证集", n, "条。")
    return train_rows


def validate_configs(model):
    def read(name):
        return json.loads((model / name).read_text("utf-8"))
    config = read("config.json")
    expected = dict(model_type="qwen2_vl", hidden_size=1536, num_hidden_layers=28,
                    bos_token_id=151643, eos_token_id=151645, image_token_id=151655)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("config.json 与 Qwen2-VL-2B-Instruct 不一致。")
    proc = read("preprocessor_config.json")
    if proc.get("processor_class") != "Qwen2VLProcessor" or proc.get("merge_size") != 2:
        raise ValueError("图像处理器配置不匹配。")
    if "<|image_pad|>" not in read("chat_template.json").get("chat_template", ""):
        raise ValueError("对话模板缺少图像占位符。")
    if read("generation_config.json").get("pad_token_id") != 151643:
        raise ValueError("生成参数中的填充词编号不符。")
    extra = read("tokenizer_config.json")["added_tokens_decoder"]
    for token, idx in SPECIAL.items():
        if extra.get(str(idx), {}).get("content") != token:
            raise ValueError(f"tokenizer_config.json 中 {token} 编号不符。")
    index = read(INDEX)
    if (set(index["weight_map"].values()) != set(SHARDS)
            or index["metadata"]["total_size"] != 4417971200):
        raise ValueError("Qwen2-VL-2B 权重索引不符。")


def validate_tokenizer(path):
    from tokenizers import Tokenizer
    if not 1_000_000 < path.stat().st_size < 30_000_000:
        raise ValueError("tokenizer.json 文件大小异常。")
    raw = json.loads(path.read_text("utf-8"))
    if raw["model"]["type"] != "BPE" or len(raw["model"]["vocab"]) != 151643:
        raise ValueError("分词器的 BPE 词表不匹配。")
    # Some releases put visual tokens only in added_tokens_decoder. Validate
    # that local mapping first and the fully assembled processor again below.
    ids = {e["content"]: e["id"] for e in raw.get("added_tokens", [])}
    inverse = {idx: text for text, idx in ids.items()}
    for token, idx in SPECIAL.items():
        if ((idx <= 151645 and token not in ids) or ids.get(token, idx) != idx
                or inverse.get(idx, token) != token):
            raise ValueError(f"tokenizer.json 中 {token} 应为 {idx}。")
    try:
        fast = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise ValueError("无法载入快速分词器。") from exc
    if any(fast.token_to_id(t) != idx for t, idx in SPECIAL.items() if t in ids):
        raise ValueError("快速分词器的特殊词编号不匹配。")


def validate_processor(model):
    from transformers import Qwen2VLProcessor
    proc = Qwen2VLProcessor.from_pretrained(
        str(model), use_fast=True, local_files_only=True, trust_remote_code=False)
    if (not proc.tokenizer.is_fast or proc.image_token_id != 151655
            or any(proc.tokenizer.convert_tokens_to_ids(t) != i for t, i in SPECIAL.items())):
        raise ValueError("Qwen2VLProcessor 载入后的特殊词编号不符。")
    say("快速分词器与视觉处理器校验通过。")


def validate_file(path, name):
    if name in WEIGHT_HASHES:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != WEIGHT_HASHES[name]:
            raise ValueError(f"{name} 与官方 SHA-256 不匹配。")
    elif name == "tokenizer.json":
        validate_tokenizer(path)


def check_index(model):
    from safetensors import safe_open
    config = json.loads((model / "config.json").read_text("utf-8"))
    if config.get("model_type") != "qwen2_vl":
        raise ValueError("基座模型类型不正确。")
    index = json.loads((model / INDEX).read_text("utf-8"))
    mapping = index["weight_map"]
    if set(mapping.values()) != set(SHARDS):
        raise ValueError("权重索引未指向预期的两个分片。")
    total = 0
    for shard in SHARDS:
        path = model / shard
        with path.open("rb") as fp:
            header_size = int.from_bytes(fp.read(8), "little")
        total += path.stat().st_size - header_size - 8
        with safe_open(str(path), framework="numpy") as f:
            if set(f.keys()) != {k for k, v in mapping.items() if v == shard}:
                raise ValueError("张量名称与权重索引不匹配 " + shard)
    if total != index["metadata"]["total_size"]:
        raise ValueError("分片中的张量总字节数与官方索引不匹配。")
    say(f"模型分片结构与索引一致，共 {len(mapping)} 个张量。")


def check_model(model, offline):
    missing = [name for name in CONFIGS + LARGE if not (model / name).is_file()]
    if missing and offline:
        raise FileNotFoundError(f"{model} 缺少基座文件：" + "、".join(missing))
    if missing:
        from huggingface_hub import hf_hub_download
        for name in missing:
            say("正在下载", REPO, name)
            hf_hub_download(repo_id=REPO, filename=name, local_dir=model, token=False)
    validate_configs(model)
    for name in LARGE:
        validate_file(model / name, name)
        say("本地校验通过", name)
    validate_processor(model)
    check_index(model)


def launch(args, resume):
    argv = [sys.executable, "-u", str(TRAINER), "--model", str(args.model),
            "--data", str(args.data), "--out", str(args.out),
            "--save-steps", "100", "--eval-steps", "100", "--val-limit", "32"]
    for key, value in SETTINGS.items():
        argv.extend(["--" + key.replace("_", "-"), str(value)])
    if resume:
        argv.extend(["--resume", str(resume)])
    say("正在启动本地 LoRA 训练。实时记录保存在", args.out / "progress.jsonl")
    return subprocess.call(argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_paths(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="仅离线校验本地数据和模型，不训练")
    mode.add_argument("--prepare-only", action="store_true", help="下载缺少的基座文件并校验，不训练")
    parser.add_argument("--resume", choices=["latest"], help="从输出目录的最新检查点恢复训练")
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    check_packages()
    check_data(args.data)
    check_model(args.model, args.offline)
    if args.offline or args.prepare_only:
        say("校验通过，未启动训练。")
        return 0
    return launch(args, args.resume)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print("准备失败。", type(error).__name__, str(error).split("?")[0][:450], file=sys.stderr)
        sys.exit(1)
