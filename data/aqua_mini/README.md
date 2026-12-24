---
license: cc-by-4.0
language:
- zh
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: val
    path: val.parquet
  - split: test
    path: test.parquet
---

# Aqua Mini · 水面垃圾语义标注试跑集

用于在 Mac 上检查单目标图像、问题、结构化答案与训练器的衔接。三个 Parquet 文件内嵌 JPEG，读取时保留本目录的 README.md 即可识别划分。无需原始 ZIP、远程账号或额外图片目录。

| 划分 | 目标数 | 每类 |
| --- | ---: | ---: |
| train | 96 | 16 |
| val | 12 | 2 |
| test | 12 | 2 |

**读取方式**　以本目录作为 Hugging Face Datasets 的本地数据集路径。划分名为 `train`、`val`、`test`。每组前 6 条覆盖六类。数据已经过缩小和抽样，再取前 10% 只会得到 10、1、1 条。

## 数据格式

- `image` 保存 RGB 目标图，384 × 384 像素。以原始外接框中心裁取边长约为框长边 3.5 倍的正方形，最小 144 个原图像素，缩放后保存。无文字、轮廓或类别提示。
- `query` 是中文指令。仅判断中央指定目标，提供从左上至右下的图内定位框，横纵坐标分别映射到 0–1000。
- `label` 是长度为 1 的字符串列表。第一个元素为 JSON 字符串，包含下表的六个字段。适用于单图问答。系统提示词应允许输出这些字段。
- [逐条索引](_metadata/targets.csv) 给出划分、从 0 开始的行号、原图名称、原实例编号、原始框、裁剪框和答案。两个框均按原图像素记录左上角 x、y、宽、高。

| 字段 | 取值与判断范围 |
| --- | --- |
| category | 原数据集的 bottle 瓶、cap 盖、foam 泡沫、polythene 塑料薄膜、shoe 鞋类、wrapper 包装物 |
| visibility | clear 主要轮廓可辨，partial 局部遮挡或不清，poor 主要细节难辨 |
| vegetation | separate 与植被分离，touching 轮廓相接，overlap 画面重叠，unknown 无法判断。含浮萍和水草 |
| wrap_sign | visible 可辨认绕回或交织的迹象，not_seen 可见部分未见，unknown 关键位置无法确认。本批只有后两项 |
| exposed_edge | yes 有连续外露边缘直接临开阔水面，目测至少约目标长边的四分之一。no 未见，unknown 不清楚 |
| near_structure | yes 约一个目标长边内可见岸壁、船体、桩等障碍物，no 未见，unknown 无法确认。仅指图上距离 |

## 来源与用途

原始来源为 Veningston K、Ahsan Ul Haq、Shafiya Mushtaq、Dinesh Kumar R（2026），[Multi-Task UAV Dataset for Floating Plastic Waste Detection in the Kashmir Region (AquaPlasticWaste 2026), v1](https://data.mendeley.com/datasets/zshjxgfmc3/1)，Mendeley Data，DOI [10.17632/zshjxgfmc3.1](https://doi.org/10.17632/zshjxgfmc3.1)。沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

本地压缩包中有 4,956 张原图可与多类别实例文件按编号配对。取已有类别及有效多边形，从不同原图各挑一个目标，裁剪、缩放、重编码，并为本试跑集单独划分数据。六类均衡抽样，尽量减少邻近帧跨集合出现。每张图只出现一次。后续扩展数据时如需沿用本次测试集，应按索引排除对应原图和相邻重复帧。

**标注范围**　类别来自原始标注，其余五项由 AI 逐图查看后补标，尚未经人工独立复核。样本全部含目标，没有明确绕缠正例。仅供验证数据流程，不能据此衡量真实作业安全性、抓取成功率或模型跨河道泛化能力。
