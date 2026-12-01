# Transformer Encoder–Decoder 模型

> 本文描述的是历史自实现 PyTorch Transformer 结构，不是当前主推理模型。当前 OPUS-MT Marian 架构与实测参数见 `docs/opus_mt_integration.md`。

## 结构

模型使用共享 SentencePiece 词表，源端和目标端各有 Token Embedding 与正弦位置编码。Encoder 由 3 层组成，每层包括 4 头自注意力、残差连接、LayerNorm 和两层 position-wise 前馈网络。Decoder 同样为 3 层，先做 causal masked self-attention，再通过 cross-attention 读取 Encoder 输出，最后经过前馈网络。线性投影将 Decoder 隐状态映射到 8,000 个子词类别。

当前默认轻量配置：`d_model=256`、`num_heads=4`、`d_ff=512`、dropout=0.1、最大长度 128。Padding mask 屏蔽 PAD key；Decoder self-attention mask 同时屏蔽 PAD 和未来位置；cross-attention mask 屏蔽源端 PAD。

参数量在实际默认配置的 RTX 3050 前向检查中为 10,106,688。一次 batch=2、短序列的前向/反向峰值显存约 78 MiB；这不是完整训练显存峰值。

## 模块

- `src/model/embedding.py`：Token Embedding。
- `src/model/positional_encoding.py`：正弦位置编码。
- `src/model/attention.py`：Scaled Dot-Product、Multi-Head Attention 和 mask。
- `src/model/encoder.py`：Encoder 层与堆叠。
- `src/model/decoder.py`：带因果与交叉注意力的 Decoder。
- `src/model/transformer.py`：配置与完整网络。
- `src/inference/greedy_search.py` / `beam_search.py`：有最大长度约束的解码。

## 实测

默认结构在 RTX 3050 Laptop GPU 上前向/反向成功，logits 张量为 `(2, 5, 8000)`，Loss 有限。Padding、causal、cross-attention mask、Teacher Forcing 数据切片、checkpoint、贪心与 beam 有界解码均有 pytest 覆盖。
