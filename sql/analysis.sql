USE translation_db;

-- 平行语料总数量
SELECT COUNT(*) AS parallel_pair_count FROM parallel_corpus;

-- 中英文平均句长（字符数）
SELECT AVG(LENGTH(en)) AS avg_en_chars,
       AVG(LENGTH(zh)) AS avg_zh_chars
FROM parallel_corpus;

-- 英文句长区间分布
SELECT CASE WHEN LENGTH(en) < 20 THEN '00-19'
            WHEN LENGTH(en) < 40 THEN '20-39'
            WHEN LENGTH(en) < 80 THEN '40-79'
            WHEN LENGTH(en) < 160 THEN '80-159'
            ELSE '160+' END AS en_length_bin,
       COUNT(*) AS pair_count
FROM parallel_corpus
GROUP BY CASE WHEN LENGTH(en) < 20 THEN '00-19'
              WHEN LENGTH(en) < 40 THEN '20-39'
              WHEN LENGTH(en) < 80 THEN '40-79'
              WHEN LENGTH(en) < 160 THEN '80-159'
              ELSE '160+' END
ORDER BY en_length_bin;

-- 中文句长区间分布
SELECT CASE WHEN LENGTH(zh) < 10 THEN '00-09'
            WHEN LENGTH(zh) < 20 THEN '10-19'
            WHEN LENGTH(zh) < 40 THEN '20-39'
            WHEN LENGTH(zh) < 80 THEN '40-79'
            ELSE '80+' END AS zh_length_bin,
       COUNT(*) AS pair_count
FROM parallel_corpus
GROUP BY CASE WHEN LENGTH(zh) < 10 THEN '00-09'
              WHEN LENGTH(zh) < 20 THEN '10-19'
              WHEN LENGTH(zh) < 40 THEN '20-39'
              WHEN LENGTH(zh) < 80 THEN '40-79'
              ELSE '80+' END
ORDER BY zh_length_bin;

-- 异常长句对统计
SELECT COUNT(*) AS abnormal_pair_count
FROM parallel_corpus
WHERE LENGTH(en) > 500 OR LENGTH(zh) > 300;
