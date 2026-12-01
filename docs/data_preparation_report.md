# 阶段 1：数据准备记录

检查/处理日期：2026-12-01  
环境：Windows Conda `nlp`，Python 3.12.16。所有文本按 UTF-8 读取，清洗产物按 UTF-8 JSONL 保存。

## 数据源检查

采用本机已有 AI Challenger 2017 训练平行语料：

- `data/AIchallenger2017/AIchallenger2017/ai_challenger_translation_train_20170904/translation_train_data_20170904/train.en`
- `data/AIchallenger2017/AIchallenger2017/ai_challenger_translation_train_20170904/translation_train_data_20170904/train.zh`

文件约 557 MB / 518 MB，UTF-8，每行一个句子。已检查文件开头 10,000 行，英中逐行配对可读。完整文件的换行符计数分别为 9,999,974 / 9,999,972，相差 2 行，因此本阶段只处理共同开头的 10,000 行；全量处理前必须定位这 2 行差异，避免静默错配。

本机还检测到 Tatoeba `cmn.txt`，约 4.15 MB、29,143 行，格式为英文、中文、授权说明三列；通用 TSV 读取器只取前两列。News Commentary v12 两个文本文件通用换行后的记录数也不相等，本阶段未用其进行训练样本准备。

## 首轮清洗结果

| 项目 | 数量 |
|---|---:|
| 输入句对 | 10,000 |
| 清洗后句对 | 9,994 |
| 完全重复句对 | 6 |
| 空句、乱码、超长过滤 | 0 |
| 训练集（约 80%） | 7,995 |
| 验证集（约 10%） | 999 |
| 测试集（约 10%） | 1,000 |

固定随机种子为 42。划分按完整句对执行，已检查三份数据的 ID 集合互不相交。测试集尚未用于训练或词表训练。

长度统计（基于清洗后 9,994 对）：英文平均 40.62 字符、8.05 个空格分词单词；中文平均 12.66 字符。英文最大 159 字符，中文最大 39 字符。

## 产物

- `data/processed/parallel_corpus.jsonl`
- `data/processed/hive/parallel_corpus.tsv`（字段以 U+0001 分隔，供 Hive 外部表读取）
- `data/processed/cleaning_stats.json`
- `data/train/train.jsonl`
- `data/validation/validation.jsonl`
- `data/test/test.jsonl`
- `logs/data_preparation.log`

JSONL 每行格式为 `{"id": 1, "en": "...", "zh": "..."}`。ID 在去重后顺序生成；切分保留原 ID，便于追踪和验证配对。

## 运行方式

```powershell
& "F:\anaconda\Scripts\conda.exe" run -n nlp python "F:\Hadoop-Transformer-Translation\scripts\prepare_data.py" `
  --en "F:\Hadoop-Transformer-Translation\data\AIchallenger2017\AIchallenger2017\ai_challenger_translation_train_20170904\translation_train_data_20170904\train.en" `
  --zh "F:\Hadoop-Transformer-Translation\data\AIchallenger2017\AIchallenger2017\ai_challenger_translation_train_20170904\translation_train_data_20170904\train.zh" `
  --source-limit 10000 --max-samples 10000 --seed 42
```

脚本默认拒绝覆盖已有输出。首轮阶段测试：`pytest tests/test_data_processing.py -q`，5 项通过。
