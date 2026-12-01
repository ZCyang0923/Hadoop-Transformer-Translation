# 环境检查与阶段状态

> 该记录保留了早期从零训练 Transformer 版本的环境快照。当前项目主流程已切换为本地 OPUS-MT Marian 模型（中文→英文）；CTranslate2 验证状态见 `docs/opus_mt_integration.md`。

检查日期：2026-12-01（Asia/Shanghai）。本报告记录已完成的只读环境探测和项目实际运行结果。没有格式化 HDFS、删除已有 HDFS 数据、修改 Hadoop 配置或重启集群。HDFS 写入仅针对确认不存在的 `/translation` 项目目录。

## Windows 本地环境

- 项目目录：`F:\Hadoop-Transformer-Translation`。
- Conda：`F:\anaconda\Scripts\conda.exe`；`nlp` 环境存在。
- Python：`F:\anaconda\envs\nlp\python.exe`，Python 3.12.16。
- PyTorch：2.15.0+cu132；CUDA 可用；设备为 NVIDIA GeForce RTX 3050 Laptop GPU，4GB 显存。
- SentencePiece、SacreBLEU、Streamlit、PyYAML、Matplotlib、pytest 等项目依赖已安装并导入检查通过。
- Hadoop Streaming 节点使用 Python 2.7.5；本地训练与推理使用 `nlp` 的 Python 3.12.16。

## Hadoop 集群实测

Windows SSH 配置别名 `hadoop102/103/104` 和私钥认证已成功使用。三台主机均以 `jax` 登录成功并通过 `jps` 检查。节点角色如下：

| 节点 | NameNode | ResourceManager | DataNode / NodeManager | 其他服务 |
|---|---|---|---|---|
| hadoop102 | nn1 standby | rm1 standby | 两者均运行 | ZKFC、ZooKeeper follower、JobHistoryServer |
| hadoop103 | nn2 active | rm2 active | 两者均运行 | ZKFC、ZooKeeper leader |
| hadoop104 | 无 | 无 | 两者均运行 | Hive Metastore、HiveServer2、MySQL |

Hadoop 版本 3.1.3，HDFS nameservice 为 `ns1`。YARN REST/CLI 显示 rm2（hadoop103）为 ACTIVE，三台 NodeManager 都是 RUNNING。三节点互通由用户确认，Ncat 结果及宿主机 TCP 探测也确认 SSH 端口可达。HiveServer2 已从 hadoop103 通过 Beeline 成功连接 hadoop104:10000。

已在 HDFS 创建 `/translation/raw/`、`processed/`、`train/`、`validation/`、`test/`、`statistics/` 及 Hive 子目录，上传首轮数据样本和切分文件，核对 HDFS 长度与本地一致，副本数为 3。上传明细见 `docs/cluster_guide.md`。

Hadoop Streaming 作业已真实提交并由 YARN 成功执行：2 Mapper、1 Reducer，输入 9,994 对，耗时 24 秒，输出 `/translation/statistics/mr_20261201_161508`。容器日志显示实际 task 都运行在 hadoop102；本次小样本作业没有跨节点执行。Hive 数据库、外部表及统计查询已成功执行。

## 本机数据与训练结果

本机已有 AI Challenger 2017 中英训练文件。英文/中文全量换行记录分别为 9,999,974 和 9,999,972，因此本轮只使用共同开头的 10,000 对，未对全量文件静默 zip。清洗去重后 9,994 对，按 80/10/10 划分为 7,995 / 999 / 1,000。详细统计见 `docs/data_preparation_report.md`。

共享 SentencePiece 8,000 词表只使用训练集训练。两方向 Transformer 均在 RTX 3050 上真实训练、早停并保存 checkpoint；SacreBLEU 在测试集实测为 en→zh 8.90、zh→en 5.42。分数不高，且训练/验证损失显示过拟合迹象。实验详情见 `docs/experiment_report.md`。

pytest 测试 13 项通过，Streamlit 本地服务 HTTP 检查为 200。启动方式见 `README.md`。

## 当前需要注意

V1 的真实流水线已覆盖小样本处理、HDFS、YARN Streaming、Hive、双向 Transformer 训练/推理、BLEU 和 Web 页面。全量 AI Challenger 文件的 2 行差异尚未定位；扩展到全量前需要先核对行错位。当前 YARN 作业只在 hadoop102 执行 task，不能描述为这次作业实现了多节点计算。
