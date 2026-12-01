USE translation_db;

CREATE EXTERNAL TABLE IF NOT EXISTS parallel_corpus (
  id BIGINT,
  en STRING,
  zh STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY '\001'
STORED AS TEXTFILE
LOCATION 'hdfs://ns1/translation/processed/hive'
TBLPROPERTIES ('serialization.encoding'='UTF-8');
