# 阶段 3：共享 SentencePiece 词表

检查日期：2026-12-01。使用 Windows Conda `nlp`（Python 3.12.16、SentencePiece 0.2.3）。

## 训练设置与来源

- 算法：SentencePiece BPE，共享英中词表。
- 请求及实际词表大小：8,000。
- 训练输入：`data/train/train.jsonl` 中 7,995 个训练句对；验证集和测试集未参与词表训练。
- 特殊 Token：PAD=0、UNK=1、BOS=2、EOS=3。
- 使用 identity 规范化规则，保留输入中的中文/英文标点形式。

## 产物

- `models/tokenizer/shared_spm_8000.model`
- `models/tokenizer/shared_spm_8000.vocab`
- `models/tokenizer/shared_tokenizer_config.json`
- `data/tokenized/train.jsonl`（7,995 对）
- `data/tokenized/validation.jsonl`（999 对）
- `data/tokenized/test.jsonl`（1,000 对）

编码 JSONL 同时保留句对 ID 和 `en_ids` / `zh_ids`，两端均带 BOS/EOS。

## 测试

SentencePiece 特殊 Token、编码/解码与数据处理测试：6 项通过。运行：

```powershell
& "F:\anaconda\envs\nlp\python.exe" -m pytest "F:\Hadoop-Transformer-Translation\tests" -q
```
