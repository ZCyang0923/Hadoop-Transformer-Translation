# Hadoop 集群指南（阶段 2 实测记录）

检查日期：2026-12-01。集群通过 SSH、HDFS/YARN CLI、WebHDFS 和 REST 实测；上传前先确认 `/translation` 不存在，只创建本项目目录并写入此前确认不存在的文件路径。

## 实际角色与服务状态

| 主机 | NameNode | ResourceManager | DataNode | NodeManager | 其他 |
|---|---|---|---|---|---|
| hadoop102 | nn1 standby | rm1 standby | 有 | 有 | ZKFC healthy；ZooKeeper follower；JobHistoryServer |
| hadoop103 | nn2 active | rm2 active | 有 | 有 | ZKFC；ZooKeeper leader |
| hadoop104 | 无 | 无 | 有 | 有 | Hive Metastore、HiveServer2、MySQL |

NameNode/ResourceManager 角色来源于用户提供的进程检查表。宿主机实际查询 RM REST 得到 103 为 `ACTIVE`、版本 Hadoop 3.1.3；`yarn node -list -all` 返回 hadoop102、103、104 三个 NodeManager 均为 `RUNNING`。

## HDFS 数据目录和上传记录

上传前通过 WebHDFS 查询确认 `/translation` 不存在，随后创建以下项目目录：

```text
/translation/raw/
/translation/processed/
/translation/processed/hive/
/translation/train/
/translation/validation/
/translation/test/
/translation/statistics/
```

当前首轮样本文件已写入 HDFS：

| HDFS 文件 | 字节数 | 副本数 |
|---|---:|---:|
| `/translation/raw/initial_sample.jsonl` | 1,110,487 | 3 |
| `/translation/processed/parallel_corpus.jsonl` | 1,109,976 | 3 |
| `/translation/processed/hive/parallel_corpus.tsv` | 849,976 | 3 |
| `/translation/train/train.jsonl` | 889,798 | 3 |
| `/translation/validation/validation.jsonl` | 110,014 | 3 |
| `/translation/test/test.jsonl` | 110,164 | 3 |
| `/translation/statistics/cleaning_stats.json` | 777 | 3 |
| `/translation/statistics/hive_analysis_stats.json` | 551 | 3 |

每个文件均通过 WebHDFS `GETFILESTATUS` 检查长度与本地一致；清洗后 JSONL 还通过 WebHDFS `OPEN` 读取并核对了开头内容。副本数为 3。此处 raw 是首轮的 10,000 对未清洗样本，不是约 10GB 的全量原始 AI Challenger 文件。

## YARN MapReduce 作业实测

代码：`src/hadoop/mapper.py`、`src/hadoop/reducer.py`、`scripts/run_mapreduce.sh`。Mapper/Reducer 使用 Python 2.7.5 兼容语法和标准库。作业从 hadoop103 使用 Hadoop Streaming 3.1.3 实际提交到 YARN，并成功完成：

- YARN application：`application_1796109325627_0001`
- MapReduce job：`job_1796109325627_0001`
- 输入：`/translation/processed/parallel_corpus.jsonl`
- Map 输入记录：9,994；Mapper 任务：2；Reducer 任务：1
- Map 输出记录：59,964；Reducer 输出记录：5
- 作业耗时：24 秒；失败 shuffle：0
- HDFS 输出：`/translation/statistics/mr_20261201_161508`
- 本地作业日志：`logs/mapreduce_20261201_161508.log`
- YARN 容器日志：`logs/yarn_application_1796109325627_0001.log`
- 作业机器可读摘要：`logs/mapreduce_result.json`

YARN 容器日志显示 2 个 Mapper 与 1 个 Reducer 都运行在 hadoop102。因此这是一次真实的 YARN MapReduce 作业，但该次小样本作业只在单个节点执行任务；虽然三个 NodeManager 都处于 RUNNING，不能把本次结果描述成多节点共同计算。

数据规模扩大后可在提交节点再次执行：

```bash
cd /path/to/Hadoop-Transformer-Translation
python --version                 # 需确认该节点 mapper 运行时为 Python 2.7.x
HADOOP_HOME=/opt/module/hadoop-3.1.3 \
HDFS_URI=hdfs://ns1 \
bash scripts/run_mapreduce.sh
```

脚本会生成唯一输出路径 `/translation/statistics/mr_<timestamp>`，拒绝覆盖已有路径，并保存 YARN/Hadoop 日志、退出码和运行秒数。作业成功后用下面命令核验输出和参与节点：

```bash
hdfs dfs -ls /translation/statistics/mr_*
hdfs dfs -cat /translation/statistics/mr_*/part-*
yarn application -list -appStates ALL
yarn logs -applicationId <application_id>
```

RM Web UI 中的三个 RUNNING NodeManager 证明集群具备三节点注册，但只有 MapReduce 作业的 YARN 容器/日志才能证明该次任务实际在哪些节点运行。

## Hive 实测

Hive Metastore、HiveServer2、MySQL 位于 hadoop104。已从 hadoop103 用 Beeline 连接 `jdbc:hive2://hadoop104:10000`，创建 `translation_db` 和外部表 `parallel_corpus`，并实际运行 `sql/analysis.sql`。Hive 表读取 HDFS 路径 `hdfs://ns1/translation/processed/hive`，字段分隔符为 U+0001。实测：总句对 9,994；英文平均字符数 40.620272；中文平均字符数 12.655093；异常长句对 0。长度分布：英文 0–19: 926、20–39: 4,188、40–79: 4,675、80–159: 205；中文 0–9: 2,879、10–19: 6,165、20–39: 950。实际查询日志保存在 `logs/hive_analysis_20261201_161641.log`。
