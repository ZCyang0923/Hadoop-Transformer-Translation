from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui import apply_theme, render_shell

st.set_page_config(page_title="LinguaLab · 中英翻译", page_icon="🌐", layout="wide",
                   initial_sidebar_state="expanded")
st.logo(str(ROOT / "app/assets/brand.svg"), size="large")

pages = [
    st.Page(str(ROOT / "app/pages/01_机器翻译.py"), title="机器翻译", icon="🌐", default=True),
    st.Page(str(ROOT / "app/pages/02_模型信息.py"), title="模型信息", icon="🧠"),
    st.Page(str(ROOT / "app/pages/03_数据分析.py"), title="数据分析", icon="📊"),
    st.Page(str(ROOT / "app/pages/04_训练记录.py"), title="训练记录", icon="📈"),
]
navigation = st.navigation(pages, position="sidebar")
apply_theme()
render_shell()
navigation.run()
