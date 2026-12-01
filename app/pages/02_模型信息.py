import json
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from src.inference.opus_metadata import read_opus_metadata
from src.utils.config import load_config

st.markdown('<div class="section-kicker">MODEL OVERVIEW</div>', unsafe_allow_html=True)
st.title("模型信息")
st.caption("当前线上翻译使用本地 OPUS-MT Marian Transformer；旧版随机初始化模型仅作为可选课程实验保留。")

config = load_config()
local = config.get("local", {})
model_dir = Path(local.get("opus_model_path", ""))
converted_dir = Path(local.get("opus_converted_path", ""))
translated_before = bool(st.session_state.get("translation_result"))

try:
    metadata = read_opus_metadata(model_dir)
    st.success("模型权重与配置已读取")
    with st.container(border=True):
        left, right = st.columns([2, 1])
        with left:
            st.markdown("### OPUS-MT ZHO → ENG")
            st.markdown("Helsinki-NLP / OPUS · Marian NMT · SentencePiece")
            st.caption("预训练模型，本项目直接推理；没有使用本项目语料重新训练或微调该权重。")
        with right:
            state = "本会话已推理" if translated_before else (
                "本地文件已就绪" if converted_dir.is_dir() else "等待转换")
            st.markdown("**运行状态**")
            st.markdown("🟢 {}".format(state) if converted_dir.is_dir() else "🟠 {}".format(state))

    cards = st.columns(4)
    cards[0].metric("模型架构", metadata.get("type", "unknown").upper())
    cards[1].metric("参数量", "{:.1f}M".format(metadata["parameter_count"] / 1_000_000))
    cards[2].metric("Encoder / Decoder", "{} / {} 层".format(
        metadata.get("encoder_layers"), metadata.get("decoder_layers")))
    cards[3].metric("Attention Heads", metadata.get("attention_heads", "—"))

    with st.container(border=True):
        st.markdown("#### 技术规格")
        a, b, c = st.columns(3)
        a.write("**隐藏维度**  {}".format(metadata.get("d_model", "—")))
        b.write("**前馈维度**  {}".format(metadata.get("d_ff", "—")))
        c.write("**词表维度**  {}".format(" / ".join(map(str, metadata.get("dim-vocabs", [])))))
        st.write("**来源语料**  OPUS / Tatoeba · **翻译方向**  中文（简体）→ English")
        st.write("**SentencePiece**  源端与目标端各 32,000 子词 · **权重精度**  本地转换模型")
        st.caption("原始 Marian 权重 {:.1f} MB；转换模型目录：{}".format(
            metadata["weight_bytes"] / 1024 ** 2, converted_dir))
        st.code(str(model_dir), language=None)

    if not converted_dir.is_dir():
        st.warning("转换后的推理文件尚未就绪。请先运行 scripts/convert_opus_model.py。")
except Exception as exc:
    st.error("无法读取本地 OPUS-MT 元数据：{}".format(exc))

evaluation = ROOT / "models/evaluations/opus_mt_zh_en_bleu.json"
if evaluation.exists():
    result = json.loads(evaluation.read_text(encoding="utf-8"))
    st.markdown("### 测试集表现")
    cards = st.columns(4)
    cards[0].metric("SacreBLEU", "{:.2f}".format(result["bleu"]))
    cards[1].metric("测试样本", result["test_samples"])
    cards[2].metric("平均推理", "{:.3f}s / 句".format(result["average_sentence_seconds"]))
    cards[3].metric("实际设备", "{} · {}".format(result["device"], result["compute_type"]))
    st.caption("仅代表该 OPUS-MT 预训练模型在当前测试切分上的实测，不是项目自训练或微调成绩。")
else:
    st.info("尚无测试集 BLEU 记录。运行 src/inference/evaluate_opus_mt.py 后，本页会展示实际评估结果。")
