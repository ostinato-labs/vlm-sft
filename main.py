import csv
import json
import re
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from trl.data_utils import prepare_multimodal_messages

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "aqua_mini"
CHECKPOINT = ROOT / "qwen2-2b-instruct-trl-sft-trash" / "checkpoint-9"
RESULTS_DIR = ROOT / "eval_results"
MAX_NEW_TOKENS = 256
FIELDS = (
    "category", "visibility", "vegetation", "wrap_sign", "exposed_edge", "near_structure"
)

system_message = """
你是一个无人机河面垃圾识别视觉模型。
你的任务是识别水面垃圾的类别、可见程度、植被关系、
缠绕迹象、外露边缘以及周围障碍物。

仅根据图片中可观察到的信息进行判断。
严格按照用户要求输出 JSON，不添加额外字段或解释。
"""


def build_prompt(query):
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": query},
    ]


def to_sft(sample):
    return {
        "prompt": build_prompt(sample["query"]),
        "completion": [
            {"role": "assistant", "content": sample["label"][0]}
        ],
    }


def load_training_data():
    train, val = load_dataset(str(DATA_DIR), split=["train", "val"])
    return (
        train.map(to_sft, remove_columns=["query", "label"]),
        val.map(to_sft, remove_columns=["query", "label"]),
    )


@torch.inference_mode()
def generate_text_from_sample(model, processor, sample, max_new_tokens=MAX_NEW_TOKENS):
    prompt = sample["prompt"] if "prompt" in sample else build_prompt(sample["query"])
    messages = prepare_multimodal_messages(prompt, images=[sample["image"]])
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    answer_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(
        answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()


def parse_prediction(text):
    # 允许模型在 JSON 外包一层 Markdown 代码块，不从残缺文本猜测答案。
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.I | re.S)
    try:
        obj = json.loads(block.group(1) if block else text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def leading_fields(text):
    """只用于离线评分。读取未闭合 JSON 起始处已经完整生成的目标字段。"""
    body = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.I).lstrip()
    if not body.startswith("{"):
        return {}
    fields = {}
    decoder = json.JSONDecoder()
    pos = 0
    while len(fields) < len(FIELDS):
        pair = re.match(r'\s*"([a-z_]+)"\s*:\s*', body[pos + 1:])
        if not pair or pair[1] not in FIELDS or pair[1] in fields:
            break
        try:
            value, end = decoder.raw_decode(body, pos + 1 + pair.end())
        except json.JSONDecodeError:
            break
        remaining = body[end:].lstrip()
        if remaining and remaining[0] not in ",}":
            break
        fields[pair[1]] = value
        if not remaining.startswith(","):
            break
        pos = len(body) - len(remaining)
    return fields


def score_prediction(text, reference):
    prediction = parse_prediction(text)
    values = prediction if prediction is not None else leading_fields(text)
    return {
        "raw": text,
        "prediction": prediction,
        "field_values": {k: values[k] for k in FIELDS if k in values},
        "field_correct": {k: values.get(k) == reference[k] for k in FIELDS},
        "correct": {k: (prediction or {}).get(k) == reference[k] for k in FIELDS},
    }


def summarize(rows, metric):
    total = len(rows)
    stats = []
    for field in FIELDS:
        before = sum(row["before"][metric][field] for row in rows)
        after = sum(row["after"][metric][field] for row in rows)
        stats.append({
            "scoring": "fields" if metric == "field_correct" else "parsed_json",
            "field": field,
            "total": total,
            "before_correct": before,
            "after_correct": after,
            "before_pct": round(100 * before / total, 2),
            "after_pct": round(100 * after / total, 2),
            "delta_pp": round(100 * (after - before) / total, 2),
        })
    return stats


def report_results(rows, base):
    stats = []
    totals = {}
    for metric, title in (("field_correct", "逐字段对比（含未闭合 JSON 开头的完整字段）"),
                          ("correct", "完整 JSON 对比（允许代码围栏，解析失败整条计错）")):
        data = summarize(rows, metric)
        stats.extend(data)
        print(f"\n{title}\n字段              微调前           微调后          变化(百分点)")
        for item in data:
            n = item["total"]
            print(f"{item['field']:<16} {item['before_correct']:2}/{n} {item['before_pct']:6.2f}%"
                  f"    {item['after_correct']:2}/{n} {item['after_pct']:6.2f}%    {item['delta_pp']:+7.2f}")
        for key, name in (("before", "微调前"), ("after", "微调后")):
            hits = sum(sum(row[key][metric].values()) for row in rows)
            exact = sum(all(row[key][metric].values()) for row in rows)
            count = len(rows) * len(FIELDS)
            totals.setdefault(data[0]["scoring"], {})[key] = {
                "correct": hits, "total": count, "all_six": exact,
            }
            print(f"{name} 字段总准确率 {hits}/{count} ({hits / count:.2%})，六项全对 {exact}/{len(rows)}")
    parsed = {
        key: sum(row[key]["prediction"] is not None for row in rows)
        for key in ("before", "after")
    }
    print(f"可解析 JSON：微调前 {parsed['before']}/{len(rows)}，微调后 {parsed['after']}/{len(rows)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "field_accuracy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    report = {
        "base_model": base, "adapter": str(CHECKPOINT.relative_to(ROOT)),
        "split": "test", "system_message": system_message,
        "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
        "parsed_json_count": parsed, "totals": totals,
        "metrics": stats, "samples": rows,
    }
    (RESULTS_DIR / "predictions.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"对比结果已保存到 {RESULTS_DIR}")


def compare():
    test = Dataset.from_parquet(str(DATA_DIR / "test.parquet"), split="test")
    if not len(test):
        raise ValueError("测试集为空")
    processor = Qwen2VLProcessor.from_pretrained(CHECKPOINT)
    # checkpoint-9 为 LoRA，Transformers 会一并加载 adapter_config 中指定的基座。
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(CHECKPOINT), device_map="auto", dtype=torch.bfloat16
    ).eval()
    adapter = json.loads((CHECKPOINT / "adapter_config.json").read_text(encoding="utf-8"))
    base = adapter["base_model_name_or_path"]
    print(f"基座 {base} | LoRA {CHECKPOINT.name} | {model.device} | {len(test)} 条测试数据")
    rows = []
    for index, sample in enumerate(test):
        reference = json.loads(sample["label"][0])
        if set(reference) != set(FIELDS):
            raise ValueError(f"测试集第 {index} 行的参考答案字段不完整")
        rows.append({"index": index, "query": sample["query"], "reference": reference})

    # 两轮使用相同图片、提示词、解码参数和权重精度，仅切换 LoRA。
    for key, title in (("before", "微调前"), ("after", "微调后")):
        if key == "before":
            model.disable_adapters()
        else:
            model.enable_adapters()
        model.eval()
        for row, sample in zip(rows, test, strict=True):
            inputs = {"image": sample["image"], "query": sample["query"]}
            text = generate_text_from_sample(model, processor, inputs)
            result = score_prediction(text, row["reference"])
            row[key] = result
            hits = sum(result["field_correct"].values())
            print(f"{title} {row['index'] + 1:2}/{len(rows)}  {hits}/{len(FIELDS)} 字段匹配", flush=True)

    report_results(rows, base)


if __name__ == "__main__":
    compare()


# train_dataset, eval_dataset = load_training_data()
# model_id = "Qwen/Qwen2-VL-2B-Instruct"
# from transformers import BitsAndBytesConfig

# # BitsAndBytesConfig int-4 config
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
# )

# # Load model and tokenizer
# model = Qwen2VLForConditionalGeneration.from_pretrained(
#     model_id, device_map="auto", torch_dtype=torch.bfloat16, quantization_config=bnb_config
# )
# processor = Qwen2VLProcessor.from_pretrained(model_id)

# from peft import LoraConfig

# # Configure LoRA
# peft_config = LoraConfig(
#     lora_alpha=16,
#     lora_dropout=0.05,
#     r=8,
#     bias="none",
#     target_modules=["q_proj", "v_proj"],
#     task_type="CAUSAL_LM",
# )

# from trl import SFTConfig

# # Configure training arguments
# training_args = SFTConfig(
#     output_dir="qwen2-2b-instruct-trl-sft-trash",  # Directory to save the model
#     num_train_epochs=3,  # Number of training epochs
#     per_device_train_batch_size=4,  # Batch size for training
#     per_device_eval_batch_size=4,  # Batch size for evaluation
#     gradient_accumulation_steps=8,  # Steps to accumulate gradients
#     gradient_checkpointing_kwargs={"use_reentrant": False},  # Options for gradient checkpointing
#     max_length=None,
#     # Optimizer and scheduler settings
#     optim="adamw_torch_fused",  # Optimizer type
#     learning_rate=2e-4,  # Learning rate for training
#     # Logging and evaluation
#     logging_steps=10,  # Steps interval for logging
#     eval_steps=10,  # Steps interval for evaluation
#     eval_strategy="steps",  # Strategy for evaluation
#     save_strategy="steps",  # Strategy for saving the model
#     save_steps=20,  # Steps interval for saving
#     # Mixed precision and gradient settings
#     bf16=True,  # Use bfloat16 precision
#     max_grad_norm=0.3,  # Maximum norm for gradient clipping
#     # warmup_ratio=0.03,  # Ratio of total steps for warmup
#     # Hub and reporting
#     push_to_hub=True,  # Whether to push model to Hugging Face Hub
#     report_to="trackio",  # Reporting tool for tracking metrics
# )

# import trackio

# trackio.init(
#     project="qwen2-2b-instruct-trl-sft-trash",
#     name="qwen2-2b-instruct-trl-sft-trash",
#     config=training_args,
#     space_id=training_args.output_dir + "-trackio",
# )

# from trl import SFTTrainer

# trainer = SFTTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=eval_dataset,
#     peft_config=peft_config,
#     processing_class=processor,
# )

# trainer.train()

# trainer.save_model(training_args.output_dir)
