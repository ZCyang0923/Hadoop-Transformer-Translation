# OPUS-MT Marian 模型接入记录

检查/验证日期：2026-12-01。当前主推理方向固定为**中文 → 英文**，来自用户指定的本地 `opus-2020-07-14` 模型包。

## 模型格式与覆盖范围

- `README.md` 的模型卡信息：OPUS Tatoeba、zho-eng、Transformer、SentencePiece 32k/32k；该模型仅提供中文到英文方向，项目不再提供英文到中文翻译。
- `config.mk` 标注 `LANGPAIRSTR=zho-eng`、`TRGLANGS=eng`，并使用 Tatoeba train/dev/test。
- `decoder.yml` 默认 beam size 为 6、归一化系数 1；项目推理默认 beam size 4，可在配置中调整。
- `.npz` 内嵌 Marian 配置：`type=transformer`、Encoder/Decoder 各 6 层、`dim-emb=512`、FFN=2048、8 heads、词表维度 65,000×2。文件包含 255 个数组，ZIP CRC 检查通过，大小约 310 MB。
- `source.spm` 和 `target.spm` 均由 SentencePiece 0.2.3 成功加载，子词词表各 32,000。Marian YAML vocab 有 65,000 项。`source.tcmodel` 为 0 字节、`target.tcmodel` 缺失；本接入使用有效的 `.spm` 文件，不依赖 `.tcmodel`。
- 当前模型目录是 Marian 格式，不能作为 Hugging Face `from_pretrained` 权重加载。

## 推理路径

使用 CTranslate2 官方 Marian/OPUS-MT converter 转换 `.npz` 与 Marian YAML vocab，再用源 SentencePiece 编码中文、目标 SentencePiece 解码英文。实际转换产物保存在 `models/opus_mt/zh_en_ct2`，本次 float16 模型文件约 157 MB。它由已下载权重转换得来，没有联网获取或重新初始化权重。

Windows Python 3.12.16 隔离环境实测安装 CTranslate2 4.9.1 成功；本地模型成功转换并由 CTranslate2 加载。CPU int8 推理得到真实译文，例如测试集中：

| 中文原文 | 模型译文 | 测试集参考 |
|---|---|---|
| 一开始我以为她在讲电话， | At first I thought she was on the phone. | At first I thought maybe she was on her phone, |
| 一年以前他成为队中一员。 | A year ago, he became a member of the team. | A year ago, he walked on as a junior. |

隔离环境的 20 条测试样本 smoke evaluation 曾测得 SacreBLEU 21.09；随后已对完整的 1,000 条测试集完成正式评估，SacreBLEU **20.01**（tokenize=13a，SacreBLEU 2.6.0）。完整测试集模型加载约 0.80 秒、推理约 18.74 秒、平均约 0.0187 秒/句。结果和 1,000 条逐句预测保存在 `models/evaluations/opus_mt_zh_en_bleu.json` 与 `models/evaluations/opus_mt_zh_en_predictions.jsonl`。BLEU 表示预训练 OPUS-MT 在本项目 AI Challenger 测试切分上的实际表现，不等同于 OPUS 官方 Tatoeba 评测分数。

## GPU 与依赖

当前 RTX 3050 / PyTorch CUDA 13.2 可用；但本机没有 CTranslate2 所需的 CUDA 12 `cublas64_12.dll`。CTranslate2 显示 GPU backend 可用，但第一次调用时报缺失 DLL，翻译器捕获该运行库错误后回退到 CPU，真实翻译成功。当前没有修改已有 `nlp` Conda 环境或安装系统级 CUDA。

安装命令请使用新环境，避免污染 `nlp`：

```powershell
& "F:\anaconda\Scripts\conda.exe" create -n opus_mt python=3.12.16 pip -y
& "F:\anaconda\Scripts\conda.exe" run -n opus_mt python -m pip install -r requirements.txt
```

如需 CTranslate2 在 RTX 3050 上使用 GPU，需单独提供官方要求的 CUDA 12.x runtime（Windows wheel 要求 Visual C++ runtime）。PyTorch 自带的 CUDA 13.2 不含兼容的 `cublas64_12.dll`，所以不会误报当前 OPUS 推理使用 GPU。CPU fallback 当前可用。

## Hadoop 与 Web

旧 Hadoop/HDFS/YARN/Hive 功能未删除，Streaming 仍使用节点 Python 2.7 的标准库，模型推理只在本机进行。`scripts/batch_translate_hdfs.ps1` 通过用户现有 SSH alias/SCP 将 HDFS JSONL 暂存到 Windows、本地模型生成英文预测，再安全上传新 HDFS 目标；`scripts/batch_translate.py` 支持在已安装 Hadoop CLI 的环境直接读写 HDFS。远程 staging 路径和本地结果会保留，不自动清理用户数据。现有测试/集群运行记录请查看 `docs/cluster_guide.md`。

Streamlit 在线页使用 `st.cache_resource` 缓存模型实例，方向固定中文到英文，支持多行批量输入；模型信息从实际 Marian 权重元数据读取；旧随机初始化 Transformer 训练日志仅在训练记录页面的历史折叠区显示。

## 运行命令

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" scripts\convert_opus_model.py
& "F:\anaconda\envs\opus_mt\python.exe" scripts\translate.py "你好，很高兴认识你。"
& "F:\anaconda\envs\opus_mt\python.exe" -m src.inference.evaluate_opus_mt --test data/test/test.jsonl
& "F:\anaconda\envs\opus_mt\python.exe" run.py
```

转换脚本会拒绝覆盖已存在的转换目录；需要转换到另一路径时，复制一份私有配置并更新 `local.opus_converted_path`，不要删除已有模型产物。
