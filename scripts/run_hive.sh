#!/usr/bin/env bash
set -euo pipefail

# 在已配置 Hadoop/Hive 客户端且 HiveServer2 已运行的节点执行；本脚本不启动服务。
HIVE_HOME="${HIVE_HOME:-/opt/servers/hive-3.1.3}"
HIVE_HOST="${HIVE_HOST:-hadoop104}"
HIVE_PORT="${HIVE_PORT:-10000}"
HIVE_USER="${HIVE_USER:-jax}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BEELINE="$HIVE_HOME/bin/beeline"
[[ -x "$BEELINE" ]] || { echo "beeline not found: $BEELINE" >&2; exit 2; }
URL="jdbc:hive2://$HIVE_HOST:$HIVE_PORT"
SQL_FILE="${1:-}"

if [[ -n "$SQL_FILE" ]]; then
  exec "$BEELINE" -u "$URL" -n "$HIVE_USER" --silent=true -f "$SQL_FILE"
fi

for file in create_database.sql create_table.sql analysis.sql; do
  echo "Running $file"
  "$BEELINE" -u "$URL" -n "$HIVE_USER" --silent=true \
    -f "$PROJECT_ROOT/sql/$file"
done
