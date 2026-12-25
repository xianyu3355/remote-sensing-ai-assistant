# 遥感影像时空智能分析系统（国赛版）

在原 app.py 基础上补全了省赛评语指出的四点：Agent 编排、RAG 溯源、工具调用、测试。

## 文件结构

```
app.py                     界面（两模式）
rs_core.py                 逻辑层：模型调用/工具/RAG/校验/工具循环
requirements.txt
tests/test_core.py         19 项离线单元测试
.streamlit/secrets.toml.example
.github/workflows/ci.yml   推送后自动跑测试
```

## 运行

```bash
pip install -r requirements.txt
set DASHSCOPE_API_KEY=sk-xxxx
streamlit run app.py
```

Streamlit Cloud 部署时在 Secrets 填入：

```toml
DASHSCOPE_API_KEY = "sk-你的Key"
QWEN_MODEL = "qwen3.8-flash"
```

## 测试

```bash
python -m unittest discover -s tests -v
```
