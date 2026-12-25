@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在检查运行环境...
python -c "import streamlit" 2>nul
if errorlevel 1 (
  echo 未安装依赖，正在安装 requirements.txt ...
  python -m pip install -r requirements.txt
)
echo 启动 Web 界面，请稍候...
python -m streamlit run app.py
pause
