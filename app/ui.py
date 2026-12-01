"""Streamlit 通用视觉规范与页头。"""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def model_files_ready():
    try:
        from src.utils.config import load_config
        local = load_config().get("local", {})
        converted = Path(local.get("opus_converted_path", ROOT / "models/opus_mt/zh_en_ct2"))
    except Exception:
        converted = ROOT / "models/opus_mt/zh_en_ct2"
    return (converted / "model.bin").is_file() and (converted / "config.json").is_file()


def apply_theme():
    st.markdown("""
    <style>
    :root { --bg:#111318; --side:#171a21; --card:#1d222c; --input:#242a35;
      --text:#f3f4f6; --muted:#9ca3af; --line:#2c3340; --accent:#6366f1;
      --green:#22c55e; --radius:14px; }
    .stApp { background:var(--bg); color:var(--text); }
    [data-testid="stHeader"] { background:rgba(17,19,24,.94); }
    [data-testid="stAppViewContainer"] > .main .block-container {
      max-width:1360px; padding-top:1.35rem; padding-bottom:3rem; }
    [data-testid="stSidebar"] { background:var(--side); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
    [data-testid="stSidebarNav"] a { border-radius:10px; margin:3px 8px; }
    [data-testid="stSidebarNav"] a[aria-current="page"] { background:#252a37; border:1px solid #353b4a; }
    [data-testid="stSidebarNav"] a:hover { background:#222733; }
    h1,h2,h3 { color:var(--text); letter-spacing:-.025em; }
    p, label, .stMarkdown { color:var(--text); }
    [data-testid="stCaptionContainer"] { color:var(--muted); }
    [data-testid="stMetric"] { background:var(--card); border:1px solid var(--line);
      border-radius:var(--radius); padding:16px 18px; }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    [data-testid="stMetricValue"] { color:var(--text); }
    div[data-testid="stVerticalBlockBorderWrapper"] { background:var(--card);
      border-color:var(--line); border-radius:var(--radius); }
    .stTextArea textarea, .stTextInput input { background:var(--input); color:var(--text);
      border-color:var(--line); border-radius:12px; }
    .stSelectbox [data-baseweb="select"] > div { background:var(--input);
      border-color:var(--line); border-radius:10px; }
    .stButton > button, .stDownloadButton > button { border-radius:10px;
      border:1px solid var(--line); background:var(--card); color:var(--text);
      min-height:42px; transition:all .15s ease; }
    .stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--accent);
      color:#fff; background:#272c39; }
    .stButton > button[kind="primary"] { background:var(--accent); border-color:var(--accent);
      color:white; font-weight:650; }
    .stButton > button[kind="primary"]:hover { background:#5558e8; border-color:#5558e8; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .app-brand { display:flex; align-items:center; gap:12px; padding:4px 2px 18px; }
    .brand-mark { width:40px; height:40px; display:grid; place-items:center; border-radius:12px;
      color:white; font-weight:800; background:#4f52d9; font-size:18px; }
    .brand-name { font-size:15px; font-weight:750; color:var(--text); line-height:1.25; }
    .brand-sub { color:var(--muted); font-size:11px; margin-top:3px; }
    .topbar { display:flex; justify-content:space-between; align-items:center; gap:20px;
      border-bottom:1px solid var(--line); padding:2px 0 18px; margin-bottom:26px; }
    .topbar-title { font-size:13px; color:var(--muted); letter-spacing:.08em; text-transform:uppercase; }
    .topbar-subtitle { font-size:13px; color:var(--muted); margin-top:5px; }
    .status-pill { display:inline-flex; align-items:center; gap:8px; border:1px solid var(--line);
      background:var(--card); padding:8px 12px; border-radius:999px; color:var(--text); font-size:12px; }
    .status-dot { width:8px; height:8px; border-radius:99px; background:var(--green); }
    .status-dot.offline { background:#f59e0b; }
    .section-kicker { color:var(--muted); font-size:12px; letter-spacing:.09em;
      text-transform:uppercase; margin-bottom:8px; }
    .language-label { display:flex; align-items:center; justify-content:space-between;
      color:#d9dce4; font-size:13px; font-weight:650; padding:4px 0 10px; }
    .empty-state { min-height:225px; border:1px dashed #3a4251; background:var(--input);
      border-radius:12px; display:flex; flex-direction:column; justify-content:center;
      align-items:center; text-align:center; color:var(--muted); padding:24px; }
    .empty-icon { color:var(--accent); font-size:24px; margin-bottom:10px; }
    .result-box { background:var(--input); border:1px solid var(--line); border-radius:12px;
      min-height:225px; padding:18px; white-space:pre-wrap; line-height:1.75; color:var(--text); }
    .sidebar-status { border-top:1px solid var(--line); padding-top:16px; margin-top:18px; }
    div[data-testid="stExpander"] { border-color:var(--line); border-radius:12px; }
    </style>
    """, unsafe_allow_html=True)


def render_shell():
    ready = model_files_ready()
    with st.sidebar:
        st.markdown('<div class="sidebar-status"><div class="section-kicker">当前引擎</div>'
                    '<b>OPUS-MT · ZH → EN</b><br><span style="color:#9ca3af;font-size:12px">'
                    + ('本地模型文件就绪' if ready else '模型文件待准备')
                    + '</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="topbar"><div><div class="topbar-title">HADOOP + TRANSFORMER 翻译平台</div>'
                '<div class="topbar-subtitle">分布式语料分析 · 本地神经机器翻译</div></div>'
                '<div class="status-pill"><span class="status-dot {}"></span>{}</div></div>'.format(
                    '' if ready else 'offline', 'OPUS-MT 已就绪' if ready else '模型待准备'),
                unsafe_allow_html=True)
