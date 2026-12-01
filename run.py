"""从项目根目录启动 Streamlit。"""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
app = root / "app/app.py"
raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)], cwd=str(root)))
