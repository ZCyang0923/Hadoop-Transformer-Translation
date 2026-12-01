# V1 阶段实验记录

> 注：本文件的训练损失和 BLEU 是更早的随机初始化 PyTorch Transformer 实验记录，不是当前 OPUS-MT 预训练模型结果。当前模型的完整测试集结果见 `docs/opus_mt_integration.md`。

日期：2026-12-01。报告仅收录实际运行结果。

## 语料与划分

来源为本机 AI Challenger 2017 train.en/train.zh 的共同开头 10,000 对。清洗去重后 9,994 对，随机种子 42：train 7,995、validation 999、test 1,000。精确句对去重后再划分；SentencePiece 仅使用 train 集。

## 训练设置

Windows `nlp`：Python 3.12.16、PyTorch 2.15.0+cu132、NVIDIA RTX 3050 Laptop GPU。共享 SentencePiece BPE 词表 8,000；PAD/UNK/BOS/EOS ID 为 0/1/2/3。Transformer 参数：d_model 256、4 heads、Encoder 3 层、Decoder 3 层、d_ff 512、dropout 0.1、最大长度 128。AdamW，初始学习率 0.0003，batch 8、梯度累积 2、梯度裁剪 1.0、CUDA AMP，validation loss 早停 patience=5。

## 实测结果

| 方向 | 实际轮数 | 最佳 epoch | 最佳 train loss | 最佳 validation loss | 测试对 | SacreBLEU |
|---|---:|---:|---:|---:|---:|---:|
| 英文→中文 | 12（早停） | 7 | 4.1160 | 5.2628 | 1,000 | 8.90（tok:zh） |
| 中文→英文 | 13（早停） | 8 | 3.1726 | 4.0990 | 1,000 | 5.42（tok:13a） |

两方向的末轮训练损失继续下降，但验证损失在最佳轮后连续五轮未改善，触发早停，存在过拟合迹象。BLEU 反映当前小型样本训练效果有限；不应将模型描述为高质量翻译。测试集只用于最终 BLEU/样例评估，没有用于训练或词表拟合。

## Checkpoint 与日志

- `models/checkpoints/en_zh/best.pt`、`last.pt`、`training.jsonl`
- `models/checkpoints/zh_en/best.pt`、`last.pt`、`training.jsonl`
- `models/evaluations/en_zh_bleu.json`、`en_zh_predictions.jsonl`
- `models/evaluations/zh_en_bleu.json`、`zh_en_predictions.jsonl`

最佳模型约 121.7 MB，包含优化器状态以支持恢复训练。完整逐轮 train/validation loss、时间和显存记录在各方向 training.jsonl。

## Hadoop/Hive 实验

真实 Hadoop Streaming/YARN 作业读取 HDFS 上 9,994 对，2 个 Mapper、1 个 Reducer，24 秒成功完成，输出 `/translation/statistics/mr_20261201_161508`。YARN 日志显示所有 task 容器都位于 hadoop102；本次作业没有跨节点执行。HiveServer2 上创建 `translation_db.parallel_corpus` 并运行统计 SQL，计数 9,994，英文平均 40.6203 字符，中文平均 12.6551 字符，异常长句对 0。详细信息见 `docs/cluster_guide.md` 与 `logs/`。
