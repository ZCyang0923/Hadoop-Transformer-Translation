import html
import json
import base64
from pathlib import Path
import sys
import time

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.opus_mt import OpusMTTranslator


@st.cache_resource(show_spinner=False)
def load_translator():
    return OpusMTTranslator()


EXAMPLES = ["你好，很高兴认识你。", "今天天气很好。", "我想学习机器翻译。"]


def choose_example():
    st.session_state["translation_input"] = st.session_state["translation_example"]
    st.session_state["translation_result"] = None


def clear_translation():
    st.session_state["translation_input"] = ""
    st.session_state["translation_result"] = None


def input_changed():
    st.session_state["translation_result"] = None


st.markdown('<div class="section-kicker">AI TRANSLATION</div>', unsafe_allow_html=True)
st.title("自然、快速的中文翻译")
st.caption("由本地 OPUS-MT Marian Transformer 驱动。文本在本机推理，不会调用在线翻译 API。")

if "translation_input" not in st.session_state:
    st.session_state["translation_input"] = ""
if "translation_result" not in st.session_state:
    st.session_state["translation_result"] = None
if "translation_example" not in st.session_state:
    st.session_state["translation_example"] = EXAMPLES[0]

left, right = st.columns(2, gap="large")
with left:
    st.markdown('<div class="language-label"><span>中文（简体）</span><span>源语言</span></div>',
                unsafe_allow_html=True)
    st.selectbox("示例句子", EXAMPLES, key="translation_example", on_change=choose_example,
                 label_visibility="collapsed", placeholder="选择示例句子")
    st.text_area("输入中文", key="translation_input", height=235, max_chars=12000,
                 placeholder="在这里输入或粘贴中文内容……", on_change=input_changed,
                 label_visibility="collapsed")
    st.caption("支持多行输入，每行作为一条句子翻译。建议长文按段落分行。")

with right:
    st.markdown('<div class="language-label"><span>English</span><span>目标语言</span></div>',
                unsafe_allow_html=True)
    result = st.session_state.get("translation_result")
    if result and result.get("translations"):
        joined = "\n\n".join(result["translations"])
        st.markdown('<div class="result-box">{}</div>'.format(html.escape(joined)),
                    unsafe_allow_html=True)
        st.caption("点击下方按钮复制译文")
        payload = base64.b64encode(joined.encode("utf-8")).decode("ascii")
        st.iframe("""
          <button id="copy-result" style="background:#242a35;color:#f3f4f6;border:1px solid #384151;
          border-radius:9px;padding:9px 14px;font:600 13px system-ui;cursor:pointer;">
          ⧉ 复制译文</button>
          <span id="copy-state" style="color:#9ca3af;font:12px system-ui;margin-left:10px"></span>
          <script>
          const encoded = "%s";
          const text = new TextDecoder().decode(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)));
          document.getElementById('copy-result').addEventListener('click', async () => {
            try { await navigator.clipboard.writeText(text);
              document.getElementById('copy-state').textContent = '已复制'; }
            catch (e) { document.getElementById('copy-state').textContent = '复制失败，请手动选择文本'; }
          });
          </script>
        """ % payload, height=56)
    else:
        st.markdown('<div class="empty-state"><div class="empty-icon">✦</div>'
                    '<b style="color:#e5e7eb">翻译结果会显示在这里</b>'
                    '<span style="font-size:13px;margin-top:7px">输入中文后，点击下方开始翻译</span></div>',
                    unsafe_allow_html=True)

translate_col, clear_col = st.columns([1, 1])
with translate_col:
    do_translate = st.button("翻译为英文  →", type="primary", use_container_width=True,
                              disabled=not bool(st.session_state["translation_input"].strip()))
with clear_col:
    st.button("清空输入", use_container_width=True, on_click=clear_translation)

if do_translate:
    texts = [line.strip() for line in st.session_state["translation_input"].splitlines()
             if line.strip()]
    try:
        with st.spinner("正在加载模型并翻译…"):
            translator = load_translator()
            started = time.perf_counter()
            translations = translator.translate_batch(texts)
            inference_seconds = time.perf_counter() - started
        st.session_state["translation_result"] = {
            "translations": translations,
            "inference_seconds": inference_seconds,
            "model_load_seconds": translator.load_seconds,
            "device": translator.device,
            "compute_type": translator.compute_type,
            "input_chars": sum(len(text) for text in texts),
            "output_chars": sum(len(text) for text in translations),
            "sentence_count": len(texts),
        }
        st.rerun()
    except Exception as exc:
        st.error("模型加载或翻译失败：{}".format(exc))

result = st.session_state.get("translation_result")
if result:
    st.markdown("#### 本次翻译")
    metrics = st.columns(4)
    metrics[0].metric("推理耗时", "{:.3f}s".format(result["inference_seconds"]))
    metrics[1].metric("输入字符", result["input_chars"])
    metrics[2].metric("输出字符", result["output_chars"])
    metrics[3].metric("翻译句数", result["sentence_count"])
    st.caption("模型：本地 OPUS-MT Marian · {} / {} · 首次加载 {:.3f}s".format(
        result["device"], result["compute_type"], result["model_load_seconds"]))
