#!/usr/bin/env bash
set -euo pipefail

# 真正通过 Hadoop Streaming 提交到 YARN；要求提交节点已有 Hadoop 配置和 Python 2.7。
HADOOP_HOME="${HADOOP_HOME:-/opt/module/hadoop-3.1.3}"
HDFS_URI="${HDFS_URI:-hdfs://ns1}"
STREAMING_JAR="${STREAMING_JAR:-$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.1.3.jar}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
INPUT="${1:-$HDFS_URI/translation/processed/parallel_corpus.jsonl}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUTPUT="$HDFS_URI/translation/statistics/mr_$RUN_ID"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

python --version 2>&1 | tee "$LOG_DIR/mapreduce_$RUN_ID.log"
if ! python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (2, 7) else 1)'; then
  echo '提交端 python must be 2.7.x to match the configured cluster runtime.' >&2
  exit 2
fi
[[ -f "$STREAMING_JAR" ]] || { echo "Streaming JAR not found: $STREAMING_JAR" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/src/hadoop/mapper.py" && -f "$PROJECT_ROOT/src/hadoop/reducer.py" ]]
hdfs dfs -test -e "$INPUT"
if hdfs dfs -test -e "$OUTPUT"; then
  echo "refusing to overwrite existing output: $OUTPUT" >&2
  exit 3
fi

START=$(date +%s)
set +e
"$HADOOP_HOME/bin/hadoop" jar "$STREAMING_JAR" \
  -D mapreduce.job.name="translation-length-stats-$RUN_ID" \
  -files "$PROJECT_ROOT/src/hadoop/mapper.py,$PROJECT_ROOT/src/hadoop/reducer.py" \
  -mapper "python mapper.py" -reducer "python reducer.py" \
  -input "$INPUT" -output "$OUTPUT" 2>&1 | tee -a "$LOG_DIR/mapreduce_$RUN_ID.log"
STATUS=${PIPESTATUS[0]}
set -e
END=$(date +%s)
echo "elapsed_seconds=$((END-START))" | tee -a "$LOG_DIR/mapreduce_$RUN_ID.log"
echo "exit_code=$STATUS" | tee -a "$LOG_DIR/mapreduce_$RUN_ID.log"
if [[ "$STATUS" -ne 0 ]]; then exit "$STATUS"; fi
hdfs dfs -cat "$OUTPUT/part-*" | tee -a "$LOG_DIR/mapreduce_$RUN_ID.log"
echo "hdfs_output=$OUTPUT" | tee -a "$LOG_DIR/mapreduce_$RUN_ID.log"
