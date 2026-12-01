Set-Location "F:\Hadoop-Transformer-Translation"# Hadoop + Transformer 中英机器翻译系统

**项目版本：** V1.0  
**项目根目录：** `F:\Hadoop-Transformer-Translation`  
**当前交互翻译模型：** 本地 OPUS-MT Marian Transformer，方向为**中文 → 英文**。

本项目保留两条可选择的模型路线：

1. **默认使用预训练 OPUS-MT**：直接加载本地 Marian 权重，适合快速翻译和模型评估；不需要本项目重新训练模型。
2. **可选的自训练 Transformer**：使用项目中的 PyTorch Encoder-Decoder 实现，从随机初始化开始训练。用户可自行准备/选择训练语料、训练 SentencePiece 词表并分别训练方向。这个实验流程与 OPUS-MT 预训练模型相互独立。

Hadoop 与两种模型路线解耦：Hadoop 负责平行语料的 HDFS 分布式存储、YARN 调度的 MapReduce 批处理、Hive 统计分析；PyTorch 自训练或 OPUS-MT 的推理则在本地 Python 环境完成。**MapReduce 不负责训练 Transformer。**

## 1. 运行环境

本机已使用 Python 3.12.16。推荐把项目依赖安装在独立的 `opus_mt` Conda 环境，避免升级已有 `nlp` 环境：

```powershell
Set-Location "F:\Hadoop-Transformer-Translation"
& "F:\anaconda\Scripts\conda.exe" run -n opus_mt python -m pip install -r requirements.txt
```

如果还没有 `opus_mt` 环境，可新建后安装：

```powershell
& "F:\anaconda\Scripts\conda.exe" create -n opus_mt python=3.12.16 pip -y
& "F:\anaconda\Scripts\conda.exe" run -n opus_mt python -m pip install -r requirements.txt
```

也可以从 `environment.yml` 创建完整环境：

```powershell
& "F:\anaconda\Scripts\conda.exe" env create -f environment.yml
```

配置示例在 `config/config.example.yaml`。如需本地覆盖配置，可复制为 `config/config.yaml` 后修改；真实配置文件已加入 `.gitignore`。模型路径、Hadoop/Hive 连接信息由该配置管理，不要把密码写进配置或日志。

### GPU 情况

PyTorch 在这台电脑上能识别 RTX 3050 Laptop GPU。CTranslate2 的 GPU 推理还需要 CUDA 12.x 运行库；当前环境缺少 `cublas64_12.dll`，所以 OPUS-MT 会回退到 CPU，不会把 CPU 结果标成 GPU 推理。CPU 翻译已经实际验证可用。详见 `docs/opus_mt_integration.md`。

## 2. 默认路线：加载 OPUS-MT 并翻译

本地模型位于 `l_model/opus-2020-07-14`，是 Marian NMT `.npz` 格式，不是 Hugging Face checkpoint。模型只支持中文到英文。第一次使用需要转换为 CTranslate2 格式；当前项目中转换结果已在 `models/opus_mt/zh_en_ct2`。转换器会拒绝覆盖已有结果。

首次转换（仅在转换目录尚不存在时运行）：

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" scripts\convert_opus_model.py
```

命令行单句翻译：

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" scripts\translate.py "你好，很高兴认识你。"
```

启动 Streamlit：

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" run.py
```

浏览器打开 `http://localhost:8501`。在线页面固定为中文→英文，支持多行批量输入。模型对象会在 Streamlit 会话中缓存，避免每次点击都重新加载。

### 完整测试集 BLEU

在项目 `data/test/test.jsonl` 上计算 SacreBLEU；该切分未用于本项目自训练模型的参数训练或词表拟合。评估会保存 BLEU、原文、模型译文、参考译文、加载时间和平均单句推理时间：

```powershell
Set-Location "F:\Hadoop-Transformer-Translation"
& "F:\anaconda\envs\opus_mt\python.exe" "F:\Hadoop-Transformer-Translation\src\inference\evaluate_opus_mt.py"
```

默认测试文件为 `data/test/test.jsonl`；相对路径按项目根目录解析。小样本调试可添加 `--limit 20`，小样本 BLEU 不应当作完整测试成绩。当前完整 1,000 条测试切分实测 SacreBLEU 为 **20.01**；这是 OPUS-MT 预训练模型在本项目测试数据上的结果，不是自训练或微调结果。输出文件：

- `models/evaluations/opus_mt_zh_en_bleu.json`
- `models/evaluations/opus_mt_zh_en_predictions.jsonl`

重新运行评估会更新这两个 OPUS-MT 结果文件。

### 批量翻译

对本地 JSONL 文件批量翻译：

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" scripts\batch_translate.py `
  data\test\test.jsonl `
  --output data\results\opus_translations.jsonl
```

每行保留句对 `id` 和中文原文，写入英文预测及模型标记；旁边会生成 `.stats.json`。输出已存在时脚本会拒绝覆盖。

若要从 Windows 本地模型读取 HDFS 测试数据、翻译后再回写 HDFS：

```powershell
& powershell -ExecutionPolicy Bypass -File scripts\batch_translate_hdfs.ps1 `
  -SshHost hadoop103 `
  -HdfsInput hdfs://ns1/translation/test/test.jsonl `
  -HdfsOutput hdfs://ns1/translation/statistics/opus_mt_test_translations.jsonl
```

该流程用 SSH/SCP 暂存数据，模型只在 Windows 本机推理，再将结果和统计上传到一个新的 HDFS 路径；已有目标会被拒绝。执行机器必须能使用 SSH 配置中的节点别名并能连接集群。暂存文件会保留，便于检查和恢复。

## 3. 可选路线：从零训练项目自实现 Transformer

如果课程实验需要自行训练，可以不使用 OPUS-MT，改走下面的独立流程。该模型是随机初始化的轻量 Transformer，默认参数约为 `d_model=256`、4 heads、Encoder/Decoder 各 3 层、FFN=512；训练耗时和 BLEU 取决于数据、显卡和训练轮数。它不是预训练 OPUS-MT，也不保证达到 OPUS-MT 的质量。

### 3.1 准备数据

读取器支持 TSV、JSONL 和英文/中文分文件。当前项目已有 `data/train`、`data/validation`、`data/test`；重新生成时请选一个新的输出目录，因为脚本会拒绝覆盖已有数据。

AI Challenger 训练集示例（本机已有文件）：

```powershell
$EnFile = "F:\Hadoop-Transformer-Translation\data\AIchallenger2017\AIchallenger2017\ai_challenger_translation_train_20170904\translation_train_data_20170904\train.en"
$ZhFile = "F:\Hadoop-Transformer-Translation\data\AIchallenger2017\AIchallenger2017\ai_challenger_translation_train_20170904\translation_train_data_20170904\train.zh"
& "F:\anaconda\envs\opus_mt\python.exe" scripts\prepare_data.py `
  --en $EnFile --zh $ZhFile `
  --source-limit 10000 --max-samples 10000 --seed 42 `
  --output-dir data\custom_10k
```

预处理结果写入 `data/custom_10k/processed`、`train`、`validation`、`test` 和 `processed/hive`。清洗会去空、去重、过滤乱码和超长句，并按句对划分；不会拆散英文与中文的配对。若要流式处理已检查一致的全量双文件语料，可使用 `scripts/prepare_full_dataset.py`，并指定新的 `--output-dir`。

### 3.2 训练共享子词词表并编码

词表只使用训练集拟合；验证集和测试集复用同一个词表。

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" scripts\train_tokenizer.py `
  --train data\custom_10k\train\train.jsonl `
  --output-dir models\tokenizer\custom_10k `
  --vocab-size 8000

& "F:\anaconda\envs\opus_mt\python.exe" scripts\tokenize_data.py `
  --data-dir data\custom_10k `
  --model models\tokenizer\custom_10k\shared_spm_8000.model
```

编码后的 `train.jsonl`、`validation.jsonl`、`test.jsonl` 位于 `data/custom_10k/tokenized`。

### 3.3 训练一个或两个方向

模型从随机参数开始训练，不会加载 OPUS-MT 权重。每次实验请使用新的输出目录，避免覆盖 checkpoint 或混合训练日志。

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" -m src.training.train `
  --direction zh-en `
  --data-dir data\custom_10k\tokenized `
  --output-dir models\custom_transformer\experiment_01 `
  --epochs 20
```

如需英文→中文，再单独运行 `--direction en-zh`，并使用另一个实验输出目录。两个方向分别训练和保存；这项能力来自自训练模型流程，不表示本地 OPUS-MT 也支持反向翻译。

checkpoint、训练损失和验证损失写在 `<输出目录>/zh_en` 或 `en_zh`。最佳/末轮 checkpoint 分别是 `best.pt` 和 `last.pt`。如要续训，添加 `--resume <last.pt 路径>`。

### 3.4 评估自训练模型

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" -m src.training.evaluate `
  --direction zh-en `
  --checkpoint models\custom_transformer\experiment_01\zh_en\best.pt `
  --tokenizer models\tokenizer\custom_10k\shared_spm_8000.model `
  --test data\custom_10k\test\test.jsonl `
  --output-dir models\evaluations\custom_transformer_experiment_01
```

这里的 `src/training/evaluate.py` 是旧的自训练 Transformer 评估器，必须提供方向和 `.pt` checkpoint；不要用它评估 Marian `.npz` 或 OPUS-MT 转换模型。OPUS-MT 使用上一节的 `src/inference/evaluate_opus_mt.py`。

若使用已有默认切分的训练数据，也可以运行 `scripts/train_model.ps1`；该脚本默认训练两个方向，建议显式指定方向和环境，例如：

```powershell
& "F:\anaconda\Scripts\conda.exe" run -n opus_mt powershell -ExecutionPolicy Bypass `
  -File scripts\train_model.ps1 -Direction zh-en -Environment opus_mt
```

该包装脚本使用默认 `data/tokenized` 和 `models/checkpoints` 路径；若要隔离实验，优先使用上面的 Python 命令显式传 `--data-dir`、`--output-dir`。

## 4. Hadoop 在项目中的作用

```text
平行语料 ──> HDFS 分布式存储
                  ├──> YARN 调度 Hadoop Streaming Mapper/Reducer ──> 长度统计
                  └──> Hive 外部表与 SQL 分析 ──> 数量/长度分布/异常数据

HDFS 测试语料 ──> 暂存到 Windows ──> 本地 OPUS-MT 或自训练模型推理 ──> 预测结果写回 HDFS
```

| 技术 | 本项目中的工作 | 不负责什么 |
|---|---|---|
| HDFS | 保存 raw、processed、train、validation、test、statistics 等语料和统计结果；文件按 HDFS 块分布并按集群策略复制 | 不执行神经网络前向计算 |
| Hadoop Streaming / MapReduce | Mapper 读取句对并输出英文/中文长度、比例和区间计数；Reducer 汇总数量、均值、最大/最小值和长度区间 | 不训练 Transformer、不生成翻译 |
| YARN | 接收并调度 Hadoop Streaming MapReduce 作业，记录 application、task、容器日志和状态 | 不调度 Windows GPU 模型训练 |
| Hive | 通过外部表和 SQL 统计句对数量、平均字符数、长度分布与异常句对 | 不加载或调用翻译模型 |
| 本地 Python | 在 Windows 加载本地 OPUS-MT 进行推理；或者按需训练项目自实现的 PyTorch Transformer | 不替代 HDFS/YARN/Hive 的分布式存储和批分析 |

当前的数据职责边界是：`scripts/prepare_data.py` 在本机完成首轮读取、清洗、去重和切分；`scripts/upload_hdfs.sh` 上传新文件；Hadoop Streaming 在 HDFS 输入上真正执行批量长度统计；Hive 再查询 HDFS 上的分析表。这样 Hadoop 不只是存放文件，同时也实际处理和分析语料。Transformer 的训练/推理仍在本地 Python 运行。

### 当前集群检查记录

根据 `docs/cluster_guide.md` 中记录的用户进程检查和实际作业查询：hadoop102 是 nn1 standby / rm1 standby；hadoop103 是 nn2 active / rm2 active；三台都有 DataNode 和 NodeManager；Hive Metastore、HiveServer2、MySQL 在 hadoop104。HiveServer2 地址为 `hadoop104:10000`。

已实测一次 YARN Streaming 作业：2 个 Mapper、1 个 Reducer，输入 9,994 对，24 秒完成，结果写入 HDFS。该次容器日志显示 Mapper/Reducer 都运行在 hadoop102，因此能证明作业由 YARN 调度执行，但**不能宣称该次作业由三台机器共同计算**。三台 NodeManager 注册和某一次任务跨节点运行是两件事。

在 Hadoop 提交节点上运行 MapReduce（节点需 Hadoop 3.1.3、Python 2.7.x 和 Streaming JAR）：

```bash
HADOOP_HOME=/opt/module/hadoop-3.1.3 \
HDFS_URI=hdfs://ns1 \
bash scripts/run_mapreduce.sh
```

作业输出目录使用时间戳新路径，脚本拒绝覆盖；日志保存在项目 `logs/`。查看输出和任务节点：

```bash
hdfs dfs -ls /translation/statistics/mr_*
hdfs dfs -cat /translation/statistics/mr_*/part-*
yarn application -list -appStates ALL
yarn logs -applicationId <application_id>
```

HDFS 上传脚本 `scripts/upload_hdfs.sh` 只上传不存在的目标文件。Hive 建库、建表和统计 SQL 分别见 `sql/create_database.sql`、`sql/create_table.sql`、`sql/analysis.sql`；通过 `scripts/run_hive.sh` 在配置了 Hive 客户端的节点执行。脚本不会擅自启动或重配 Hive 服务。

## 5. 项目文件说明

### Web 页面

| 文件 | 作用 |
|---|---|
| `app/app.py` | Streamlit 首页与系统职责说明 |
| `app/pages/01_机器翻译.py` | OPUS-MT 中文→英文在线翻译；支持多行输入和翻译耗时显示 |
| `app/pages/02_模型信息.py` | 读取 Marian 模型架构、参数规模、当前测试集 BLEU 和推理设备信息 |
| `app/pages/03_数据分析.py` | 展示本地清洗统计、Hive 查询统计和句长区间图表 |
| `app/pages/04_训练记录.py` | 查看可选自训练 Transformer 的历史损失；明确与 OPUS-MT 结果区分 |

### 配置、数据、模型与日志

| 路径 | 作用 |
|---|---|
| `config/config.example.yaml` | 示例配置：本地数据/模型路径、Hadoop/Hive 连接、模型和训练参数 |
| `config/config.yaml` | 可选的本机私有覆盖配置；被 Git 忽略，不应保存密码 |
| `data/AIchallenger2017/` | 已下载的 AI Challenger 原始语料；项目不自动爬取或下载语料 |
| `data/raw/` | 原始/首轮 JSONL 样本 |
| `data/processed/` | 清洗后的句对、清洗统计和供 Hive 使用的分隔文本 |
| `data/train/`、`data/validation/`、`data/test/` | 按句对切分的数据集；自训练模型和评估流程使用 |
| `data/tokenized/` | 自训练 Transformer 使用的 token ID 数据 |
| `data/full_scale/` | 大规模语料清洗和 80/10/10 切分结果 |
| `l_model/opus-2020-07-14/` | 用户提供的原始 Marian OPUS-MT 权重、词表和 SentencePiece 文件 |
| `models/opus_mt/zh_en_ct2/` | 由上述 Marian 权重转换得到的本地 CTranslate2 推理模型 |
| `models/tokenizer/` | 自训练 Transformer 的 SentencePiece 模型、词表和配置 |
| `models/checkpoints/` | 自训练 Transformer 的最佳/末轮 checkpoint 和训练日志 |
| `models/evaluations/` | BLEU JSON 与逐句预测；`opus_mt_*` 是当前 OPUS-MT，其他旧方向结果属于自训练历史实验 |
| `logs/` | 数据准备、YARN、Hive 和其他运行日志；不应写入密码 |

`l_model/opus-2020-07-14/` 中的模型文件：

| 文件 | 作用 |
|---|---|
| `README.md` | 模型卡，记录方向、数据集、模型结构和官方评测信息 |
| `config.mk` | Marian 训练配置摘要，用于核对训练方向和数据来源 |
| `decoder.yml` | Marian 解码默认参数 |
| `*.npz` | Marian 预训练权重；CTranslate2 转换器读取此文件 |
| `*.vocab.yml` | Marian 源/目标词表，供转换器映射词表 ID |
| `source.spm`、`target.spm` | SentencePiece 源编码和目标解码模型 |
| `source.tcmodel`、`target.tcmodel` | 原始附属资产；目前 source 文件为空、target 缺失，项目推理不依赖它们 |
| `preprocess.sh`、`postprocess.sh` | 原 Marian/Moses 预处理示例脚本；当前 Python 推理流程不直接运行 |
| `LICENSE` | 模型包许可证 |

### Python 源码

| 路径 | 作用 |
|---|---|
| `src/data_processing/loader.py` | 读取 TSV、JSONL 或英文/中文分文件，输出完整句对记录 |
| `src/data_processing/cleaner.py` | 过滤空句、重复句、乱码和异常长句并生成统计 |
| `src/data_processing/splitter.py` | 固定随机种子，按完整句对拆分训练/验证/测试集 |
| `src/hadoop/hdfs_manager.py` | HDFS CLI 封装：建目录、读取、下载和拒绝覆盖地上传 |
| `src/hadoop/mapper.py` | Streaming Mapper：为每条句对输出长度、比例和区间统计 |
| `src/hadoop/reducer.py` | Streaming Reducer：汇总 Mapper 指标 |
| `src/hadoop/job_runner.py` | 调用 Streaming shell 脚本并返回运行耗时/输出 |
| `src/hive/hive_manager.py` | 用 Beeline 执行 Hive SQL；不负责启动 Hive 服务 |
| `src/tokenizer/train_tokenizer.py` | 只用训练集训练共享 SentencePiece 词表 |
| `src/tokenizer/tokenizer.py` | SentencePiece 编码/解码接口 |
| `src/model/embedding.py` | Token Embedding |
| `src/model/positional_encoding.py` | Transformer 位置编码 |
| `src/model/attention.py` | Scaled dot-product、多头注意力及 mask |
| `src/model/encoder.py` | 自训练 Transformer Encoder |
| `src/model/decoder.py` | 自训练 Transformer Decoder |
| `src/model/transformer.py` | 自训练 Encoder-Decoder 主模型 |
| `src/training/dataset.py` | 自训练模型的数据集、padding 和 batch 整理 |
| `src/training/train.py` | 自训练模型的 Teacher Forcing、优化、验证、早停与 checkpoint |
| `src/training/checkpoint.py` | 自训练模型 checkpoint 保存/恢复 |
| `src/training/evaluate.py` | 自训练模型的双向推理和 SacreBLEU；需要方向与 `.pt` checkpoint |
| `src/inference/opus_mt.py` | 本地 OPUS-MT 加载、单句/批量翻译、长输入切分及运行时回退 |
| `src/inference/opus_metadata.py` | 从 Marian `.npz` 读取模型结构与参数统计 |
| `src/inference/evaluate_opus_mt.py` | OPUS-MT 中文→英文测试集 BLEU 评估 |
| `src/inference/translator.py` | 旧自训练 Transformer 推理接口，供历史流程使用 |
| `src/inference/greedy_search.py`、`beam_search.py` | 旧自训练模型的贪心/Beam 解码 |
| `src/utils/config.py` | 读取私有配置或示例配置 |
| `src/utils/logger.py`、`metrics.py` | 日志与通用评估指标辅助函数 |
| 各源码包内的 `__init__.py` | 标记目录为可导入的 Python 包，不包含独立业务流程 |

### 脚本、SQL、测试和文档

| 路径 | 作用 |
|---|---|
| `scripts/prepare_data.py` | 小规模数据读取、清洗、统计、切分及 Hive 文本导出 |
| `scripts/prepare_full_dataset.py` | 流式处理大型双文件语料，以 SQLite 精确去重并切分 |
| `scripts/convert_opus_model.py` | Marian `.npz`/vocab 转换到 CTranslate2；拒绝覆盖已存在目录 |
| `scripts/translate.py` | 本地 OPUS-MT 单条中文翻译命令 |
| `scripts/batch_translate.py` | JSONL 本地批量翻译；可在装有 Hadoop CLI 的环境读写 HDFS |
| `scripts/batch_translate_hdfs.ps1` | Windows GPU/CPU 推理与 Hadoop HDFS 之间的 SSH/SCP 批量流程 |
| `scripts/train_tokenizer.py`、`tokenize_data.py` | 自训练路线的词表训练与数据编码 |
| `scripts/train_model.ps1` | 自训练 Transformer 的 PowerShell 包装器（默认双方向，建议显式指定方向） |
| `scripts/upload_hdfs.sh` | 上传清洗/切分数据到项目 HDFS 目录，拒绝覆盖目标 |
| `scripts/run_mapreduce.sh` | 提交 Hadoop Streaming 作业到 YARN 并记录运行日志 |
| `scripts/run_hive.sh` | 在已有 Hive 客户端上运行建库、建表、统计 SQL |
| `scripts/setup_environment.ps1` | 检查 Conda 环境、PyTorch/CUDA 和项目依赖 |
| `sql/create_database.sql` | 创建 `translation_db` |
| `sql/create_table.sql` | 创建平行语料外部表 `parallel_corpus` |
| `sql/analysis.sql` | Hive 语料数量、平均长度、长度分布和异常统计 |
| `tests/` | 数据清洗/切分、SentencePiece、模型 mask、前向、checkpoint、旧推理及本地 OPUS-MT 集成测试 |
| `tests/test_data_processing.py` | TSV/JSONL 读取、清洗和句对划分测试 |
| `tests/test_tokenizer.py` | SentencePiece 编码与解码测试 |
| `tests/test_model.py` | 自训练 Transformer 的 mask、前向传播和 loss 测试 |
| `tests/test_training_utils.py` | checkpoint、数据集与 padding 测试 |
| `tests/test_inference.py` | 旧自训练模型的贪心/Beam 解码测试 |
| `tests/test_opus_mt.py` | 本地 OPUS-MT 加载、翻译、批量和长文本测试 |
| `docs/cluster_guide.md` | 集群角色、HDFS/YARN/Hive 实测记录和检查命令 |
| `docs/opus_mt_integration.md` | Marian 模型格式、转换、CPU/GPU 和 BLEU 实测说明 |
| `docs/experiment_report.md` | 自训练 Transformer 历史实验；不是当前 OPUS-MT 指标 |
| `docs/environment_check.md`、`data_preparation_report.md`、`tokenizer_report.md` | 环境、语料和词表的阶段记录 |
| `docs/model_architecture.md`、`test_report.md` | 自训练模型架构和测试记录；当前 OPUS 增量结果另有标注 |
| `requirements.txt`、`environment.yml` | Python 依赖及独立 Conda 环境定义 |
| `.gitignore` | 忽略私有配置、语料、checkpoint、转换模型和临时文件 |
| `run.py` | 从项目根目录启动 Streamlit |

## 6. 验证

运行测试：

```powershell
& "F:\anaconda\envs\opus_mt\python.exe" -m pytest tests -q
```

如果当前环境没有安装 CTranslate2，本地 OPUS-MT 集成测试会跳过；其余自训练模型和数据处理测试仍可运行。需要检查 HDFS/YARN/Hive 时，必须在可连接 Hadoop 集群且已配置 Hadoop/Hive CLI 的节点执行相应命令。当前项目的详细测试状态和限制以 `docs/test_report.md`、`docs/cluster_guide.md`、`docs/opus_mt_integration.md` 为准。
