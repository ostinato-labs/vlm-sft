"""校验 Aqua B4 最新检查点。默认只读，指定 --run 后才会继续训练。"""
import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter

if __package__:
    from .run_aqua import SETTINGS, add_paths, check_data, check_model, launch, say
    from .train_vlm import checkpoint_path
else:
    from run_aqua import SETTINGS, add_paths, check_data, check_model, launch, say
    from train_vlm import checkpoint_path


def require(ok, err):
    if not ok:
        raise ValueError(err)


def signature(args):
    sig = SETTINGS.copy()
    for path in (args.data / "train.parquet", args.data / "val.parquet", args.model / "config.json"):
        with path.open("rb") as f:
            sig[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return sig


def verify(path, sig, rows):
    import torch
    from safetensors.torch import load_file

    step = int(path.name.removeprefix("checkpoint-"))
    batch = sig["batch_size"] * sig["grad_accum"]
    per_epoch = (rows + batch - 1) // batch
    total = per_epoch * sig["epochs"]
    require(0 < step <= total, "检查点步数超出训练计划")
    state_file = path / "training_state.pt"
    with zipfile.ZipFile(state_file) as z:
        require(z.testzip() is None, "训练状态 CRC 校验失败")
    data = torch.load(state_file, map_location="cpu", weights_only=True)
    require(data["signature"] == sig, "训练参数、数据或基座配置不匹配")
    state = data["state"]
    epoch, offset = divmod(step, per_epoch)
    require(state["step"] == step and state["samples"] == epoch * rows + offset * batch,
            "步数或样本数与目录名不一致")
    require(all(data[k].numel() > 0 for k in ("torch_rng", "cuda_rng")), "缺少随机数状态")

    cfg = json.loads((path / "adapter_config.json").read_text("utf8"))
    require(cfg["peft_type"] == "LORA" and cfg["r"] == 8
            and set(cfg["target_modules"]) == {"q_proj", "v_proj"}, "LoRA 配置不匹配")
    weights = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    moments = data["optimizer"]["state"]
    # 28 language layers, q_proj and v_proj, LoRA A and B.
    require(len(weights) == 28 * 2 * 2 == len(moments), "权重或优化器张量数不正确")
    shapes = Counter(tuple(t.shape) for t in weights.values())
    require(all(torch.isfinite(t).all().item() for t in weights.values()), "权重包含非有限值")
    for key in ("exp_avg", "exp_avg_sq"):
        require(Counter(tuple(v[key].shape) for v in moments.values()) == shapes, "优化器形状不符")
        require(all(torch.isfinite(v[key]).all().item() for v in moments.values()), "优化器包含非有限值")
    require(all(int(v["step"]) == step for v in moments.values()), "优化器步数不一致")
    return state, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_paths(parser)
    parser.add_argument("--run", action="store_true", help="核验通过后在原输出目录继续训练")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    path = checkpoint_path(args.out, "latest")
    say("正在核对数据、参数及检查点", path)
    rows = check_data(args.data)
    state, total = verify(path, signature(args), rows)
    say("已校验", path)
    say("步数", state["step"], "已处理", state["samples"], "条，剩余", total - state["step"], "步。")
    if state["step"] == total:
        say("训练已经完成。")
        return 0
    if not args.run:
        say("只读检查结束，未启动训练。")
        return 0
    check_model(args.model, offline=True)
    return launch(args, path)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print("恢复中止，保留原有记录。", type(error).__name__, str(error), file=sys.stderr)
        sys.exit(1)
