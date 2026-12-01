#!/usr/bin/env bash
set -euo pipefail

# 在已配置 Hadoop 客户端且有 HDFS 写权限的 Linux 提交节点运行。
# 每个目标都先检查是否存在，绝不覆盖已有 HDFS 文件。
HDFS_URI="${HDFS_URI:-hdfs://ns1}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
RAW_EN="${RAW_EN:-}"
RAW_ZH="${RAW_ZH:-}"

put_new() {
  local source="$1" destination="$2"
  [[ -f "$source" ]] || { echo "missing local file: $source" >&2; return 1; }
  if hdfs dfs -test -e "$destination"; then
    echo "refusing to overwrite existing HDFS path: $destination" >&2
    return 2
  fi
  hdfs dfs -put "$source" "$destination"
  hdfs dfs -test -e "$destination"
}

for dir in raw processed train validation test statistics; do
  hdfs dfs -mkdir -p "$HDFS_URI/translation/$dir"
done
hdfs dfs -mkdir -p "$HDFS_URI/translation/processed/hive"

if [[ -n "$RAW_EN" && -n "$RAW_ZH" ]]; then
  put_new "$RAW_EN" "$HDFS_URI/translation/raw/train.en"
  put_new "$RAW_ZH" "$HDFS_URI/translation/raw/train.zh"
fi

put_new "$PROJECT_ROOT/data/processed/parallel_corpus.jsonl" \
  "$HDFS_URI/translation/processed/parallel_corpus.jsonl"
put_new "$PROJECT_ROOT/data/processed/hive/parallel_corpus.tsv" \
  "$HDFS_URI/translation/processed/hive/parallel_corpus.tsv"
put_new "$PROJECT_ROOT/data/train/train.jsonl" "$HDFS_URI/translation/train/train.jsonl"
put_new "$PROJECT_ROOT/data/validation/validation.jsonl" "$HDFS_URI/translation/validation/validation.jsonl"
put_new "$PROJECT_ROOT/data/test/test.jsonl" "$HDFS_URI/translation/test/test.jsonl"
put_new "$PROJECT_ROOT/data/processed/cleaning_stats.json" \
  "$HDFS_URI/translation/statistics/cleaning_stats.json"
put_new "$PROJECT_ROOT/data/processed/hive_analysis_stats.json" \
  "$HDFS_URI/translation/statistics/hive_analysis_stats.json"

echo 'HDFS upload verification:'
hdfs dfs -ls "$HDFS_URI/translation/processed"
hdfs dfs -cat "$HDFS_URI/translation/processed/parallel_corpus.jsonl" | head -n 3
