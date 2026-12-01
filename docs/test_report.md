# V1 测试记录

> 本文件的 Transformer 双向单测为历史自训练实现测试。当前 OPUS-MT 增量验证：`nlp` 环境既有测试 14 passed、3 skipped（CTranslate2 集成因该环境未安装 CTranslate2 而跳过）；隔离运行环境的真实模型测试 3 passed，覆盖真实加载、单句、批量/空句和长文本分段。Streamlit 五个页面 AppTest 均无异常，服务健康及主页 HTTP 均为 200。完整 1,000 句测试集 SacreBLEU=20.01。当前执行主机到 `hadoop103:22` 的 SSH 探测超时，故本轮未能实测新批量翻译结果写回 HDFS；代码路径保留了安全新建/拒绝覆盖逻辑。

运行环境：`F:\anaconda\envs\nlp\python.exe`（Python 3.12.16）。

```text
pytest tests -q
13 passed
```

覆盖：TSV/JSONL 读取、UTF-8 BOM、额外 TSV 列、平行文件长度不一致保护、清洗与去重、固定随机划分、SentencePiece 特殊 Token 与解码、PAD/causal/cross-attention mask、Transformer logits/Loss/backward、checkpoint 保存加载、双向数据集、Padding、贪心/Beam 最大长度、双向 Translator 加载接口。

另有实机检查：默认 10,106,688 参数模型在 RTX 3050 上完成小批次前向/反向，logits 形状 `(2, 5, 8000)`，短批次峰值显存约 78 MiB；完整训练、两方向测试集 SacreBLEU、Streamlit HTTP 200、YARN Streaming 作业和 Hive 查询均有实际运行记录。
