import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib import font_manager
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_chinese_font():
    for family in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = family
        plt.rcParams["axes.unicode_minus"] = False
        return


def make_distribution_chart(distribution, title, color):
    labels = list(distribution)
    values = list(distribution.values())
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    fig.patch.set_facecolor("#1d222c")
    ax.set_facecolor("#1d222c")
    bars = ax.bar(labels, values, color=color, width=.62, zorder=3)
    ax.set_title(title, color="#f3f4f6", fontsize=13, loc="left", pad=14)
    ax.set_ylabel("句对数", color="#9ca3af")
    ax.tick_params(colors="#cbd0db")
    ax.grid(axis="y", color="#343b49", linewidth=.7, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#343b49")
    ax.bar_label(bars, labels=["{:,}".format(v) for v in values], padding=4,
                 color="#d1d5db", fontsize=9)
    fig.tight_layout()
    return fig


configure_chinese_font()
st.markdown('<div class="section-kicker">CORPUS INSIGHTS</div>', unsafe_allow_html=True)
st.title("数据分析")
st.caption("本地清洗统计与 Hive 查询结果分开展示，来源会明确标记。")

stats_path = ROOT / "data/processed/cleaning_stats.json"
hive_path = ROOT / "data/processed/hive_analysis_stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
hive = json.loads(hive_path.read_text(encoding="utf-8")) if hive_path.exists() else None

if stats:
    st.markdown("### 本地语料准备")
    cards = st.columns(5)
    cards[0].metric("清洗前", "{:,}".format(stats.get("before", 0)))
    cards[1].metric("清洗后", "{:,}".format(stats.get("after", 0)))
    split = stats.get("split_counts", {})
    cards[2].metric("训练集", "{:,}".format(split.get("train", 0)))
    cards[3].metric("验证集", "{:,}".format(split.get("validation", 0)))
    cards[4].metric("测试集", "{:,}".format(split.get("test", 0)))
    lengths = stats.get("lengths", {})
    with st.container(border=True):
        st.markdown("#### 清洗后长度概览 · 本地统计")
        a, b, c = st.columns(3)
        a.write("英文平均 **{} 字符**".format(lengths.get("en_char_avg", "—")))
        b.write("中文平均 **{} 字符**".format(lengths.get("zh_char_avg", "—")))
        c.write("重复句对 **{:,}**".format(stats.get("duplicate", 0)))
else:
    st.info("本地清洗统计文件尚未生成。")

if hive:
    st.markdown("### Hive 平行语料分析")
    st.caption("数据来源：真实 HiveServer2 查询结果 · {}".format(hive.get("hdfs_location", "HDFS")))
    cards = st.columns(4)
    cards[0].metric("平行句对", "{:,}".format(hive["pair_count"]))
    cards[1].metric("英文平均长度", "{:.2f} 字符".format(hive["avg_en_chars"]))
    cards[2].metric("中文平均长度", "{:.2f} 字符".format(hive["avg_zh_chars"]))
    cards[3].metric("异常长句对", "{:,}".format(hive["abnormal_pair_count"]))

    en_chart, zh_chart = st.columns(2, gap="large")
    with en_chart:
        st.pyplot(make_distribution_chart(hive["en_length_distribution"],
                                          "英文句长分布", "#6366f1"), width="stretch")
    with zh_chart:
        st.pyplot(make_distribution_chart(hive["zh_length_distribution"],
                                          "中文句长分布", "#818cf8"), width="stretch")
    with st.expander("Hive 查询来源"):
        st.code("{}\n{}".format(hive.get("source", "Hive"), hive.get("query_log", "")))
else:
    st.info("Hive 统计结果尚未导出到本地 JSON；页面不会将本地统计伪装成 Hive 结果。")
