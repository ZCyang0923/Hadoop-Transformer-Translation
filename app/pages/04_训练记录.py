import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.markdown('<div class="section-kicker">TRAINING EXPERIMENTS</div>', unsafe_allow_html=True)
st.title("训练记录")
st.caption("此处只展示项目自训练 Transformer 的真实记录；OPUS-MT 是预训练推理模型，不会伪造训练曲线。")

direction = st.selectbox("训练方向", ["zh_en", "en_zh"],
                         format_func=lambda v: "中文 → 英文" if v == "zh_en" else "英文 → 中文")
log_path = ROOT / "models/checkpoints" / direction / "training.jsonl"
if not log_path.is_file():
    st.markdown('<div class="empty-state"><div class="empty-icon">⌁</div>'
                '<b style="color:#e5e7eb">暂无训练记录</b>'
                '<span style="font-size:13px;margin-top:7px">按需运行自训练流程后，Epoch 和 Loss 曲线会出现在这里。</span></div>',
                unsafe_allow_html=True)
else:
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        st.info("训练日志文件存在，但目前没有有效记录。")
    else:
        best = min(rows, key=lambda row: row["validation_loss"])
        cards = st.columns(4)
        cards[0].metric("已记录 Epoch", len(rows))
        cards[1].metric("最佳验证损失", "{:.4f}".format(best["validation_loss"]))
        cards[2].metric("最佳 Epoch", best["epoch"])
        cards[3].metric("最近训练耗时", "{:.1f}s".format(rows[-1].get("seconds", 0)))

        with st.container(border=True):
            st.markdown("#### Loss 曲线")
            fig, ax = plt.subplots(figsize=(9, 3.8))
            fig.patch.set_facecolor("#1d222c")
            ax.set_facecolor("#1d222c")
            ax.plot([r["epoch"] for r in rows], [r["train_loss"] for r in rows],
                    color="#818cf8", linewidth=2, marker="o", markersize=3, label="Training Loss")
            ax.plot([r["epoch"] for r in rows], [r["validation_loss"] for r in rows],
                    color="#22c55e", linewidth=2, marker="o", markersize=3, label="Validation Loss")
            ax.set_xlabel("Epoch", color="#9ca3af")
            ax.set_ylabel("Loss", color="#9ca3af")
            ax.tick_params(colors="#cbd0db")
            ax.grid(color="#343b49", linewidth=.7)
            for spine in ax.spines.values():
                spine.set_color("#343b49")
            legend = ax.legend(frameon=False)
            for label in legend.get_texts():
                label.set_color("#e5e7eb")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")

        st.markdown("#### Epoch 明细")
        st.dataframe([{key: row.get(key) for key in
                       ("epoch", "train_loss", "validation_loss", "seconds")}
                      for row in rows], width="stretch", hide_index=True)

        bleu_path = ROOT / "models/evaluations" / (direction + "_bleu.json")
        if bleu_path.is_file():
            bleu = json.loads(bleu_path.read_text(encoding="utf-8"))
            st.caption("历史自训练模型 BLEU：{:.2f}（{} 条测试句）".format(
                bleu["bleu"], bleu["test_pairs"]))

with st.expander("关于当前 OPUS-MT"):
    st.write("OPUS-MT 使用已训练完成的 Marian 权重，因此不提供本项目训练 Epoch 或 Loss 曲线。它的实际 BLEU、设备和推理时间在“模型信息”页展示。")
