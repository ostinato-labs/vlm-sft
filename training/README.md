# Aqua 河面垃圾识别微调

使用 [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) 和 PEFT LoRA 识别无人机图像中指定目标的类别与状态。输入为目标附近的裁剪图和带框坐标的指令，框坐标归一化到 0–1000。模型只回答指令要求的字段。

[已训练的 LoRA 适配器](https://huggingface.co/LuxeCreed/Aqua-Qwen2-VL-2B-LoRA) 需要配合基座模型使用。此目录提供独立的训练流程，保留仓库原有的 `main.py` 和 `data/aqua_mini/`。

## 环境

在仓库根目录、已激活的 Python 3.12 虚拟环境中执行以下命令。训练需要支持 BF16 的 NVIDIA GPU。本次使用 CUDA 12.8 版 PyTorch。

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/requirements-aqua.txt
```

## 加载已发布模型并评估

`python main.py` 默认加载 [LuxeCreed/Aqua-Qwen2-VL-2B-LoRA](https://huggingface.co/LuxeCreed/Aqua-Qwen2-VL-2B-LoRA) 的适配器，基座和图像处理器来自 `Qwen/Qwen2-VL-2B-Instruct`。脚本使用仓库自带的 12 条 Mini 测试数据，分别禁用和启用 LoRA 做推理，不进行训练。对比结果写入 `eval_results/`，下载缓存位于仓库内的 `.cache/huggingface/`。

已有本地基座时，运行 `python main.py --base base_model` 即可复用它，仅从 Hugging Face 加载适配器。也可以用 `--adapter` 指定本地适配器目录。

## 用仓库自带的 Mini 数据试跑

第一条命令只在 CPU 上抽查数据。第二条命令会将缺失的基座文件下载到 `base_model/` 并校验，已有完整基座时可以将 `--prepare-only` 换成 `--offline`。最后一条命令在 GPU 上训练一步并保存检查点。

```sh
python training/train_vlm.py --data data/aqua_mini --check-data
python training/run_aqua.py --data data/aqua_mini --prepare-only
python training/train_vlm.py --model base_model --data data/aqua_mini --out runs/smoke --batch-size 4 --grad-accum 2 --val-limit 2 --max-steps 1
```

要测试断点续训，重复最后一条命令，将 `--max-steps 1` 改为 `--max-steps 2 --resume latest`。步数上限包含已完成的更新。重新开始实验请指定新的 `--out`。

## 准备完整数据并训练

下载 [AquaPlasticWaste 2026 v1](https://doi.org/10.17632/zshjxgfmc3.1) 的完整 ZIP，在下方替换为实际文件路径，无需解压。转换器会沿用 Mini 的划分，排除重复原图及相邻帧，生成训练、验证和测试三份 Parquet 及溯源记录。只想测试转换时可加 `--limit 2`，同时改用独立的输出目录。

```sh
python training/prepare_aqua.py --zip "Multi-Task UAV Dataset for Floating Plastic Waste.zip" --out data/aqua
python training/run_aqua.py --prepare-only
python training/run_aqua.py
```

本次完整数据含 18,573 条训练样本、1,915 条验证样本和 3,273 条测试样本。新增训练样本中有 18,477 条只监督 `category`。Mini 的 96 条训练样本保留六个字段，其中除类别外的五项由 AI 补标，未独立人工复核。

```json
{"category":"shoe","visibility":"partial","vegetation":"overlap","wrap_sign":"not_seen","exposed_edge":"yes","near_structure":"no"}
```

`run_aqua.py` 使用正式训练配置，冻结基座，只训练语言层 `q_proj` 和 `v_proj` 的 LoRA 参数。秩为 8，alpha 为 16，dropout 为 0.05。每批 4 条，累积 2 批，初始学习率为 0.0002，训练 3 轮，共 6,966 次更新。自定义实验可运行 `python training/train_vlm.py --help`，底层脚本有独立的默认参数。

损失只计算回答和结束标记。每 100 步及每轮结束时在固定的 32 条验证样本上计算损失，其中 24 条为单字段，8 条为六字段。该指标用于观察训练趋势，不能当作准确率。训练不读取测试集。

## 查看进度和恢复

`runs/formal_b4/` 下的 `progress.html` 显示训练进度，`progress.jsonl` 保存原始记录。确认原训练进程已停止后，先校验最新检查点，再选择是否继续。

```sh
python training/resume_b4.py
python training/resume_b4.py --run
```

如使用自定义路径，请在启动和恢复时传入相同的 `--data`、`--model` 和 `--out`。完整续训需要本地 `checkpoint-N/` 中的适配器和 `training_state.pt`，后者保存优化器、随机数状态和训练签名。仅下载公开适配器无法恢复原优化器状态。

基座、完整数据、训练输出和模型权重已加入根目录的 `.gitignore`。脚本不会自动上传训练产物。
