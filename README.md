# my_smart_qa

一个基于 **Gradio** 的智能问答助手示例项目，支持：

- 多轮对话问答
- 简单数学表达式计算（如 `25 * (8 + 2)`）
- 上传 `TXT / MD / CSV` 知识文件进行检索式回答

## 快速开始

### 1) 安装依赖

```bash
pip install -r requirements.txt
```

### 2) 启动应用

```bash
python3 app.py
```

启动后在浏览器中打开命令行输出的地址（默认 `http://127.0.0.1:7860`）。

## 知识库格式说明

### 文本格式（TXT / MD）

支持以下格式（可用 `---` 分割多个问答块）：

```text
Q: 什么是向量数据库？
A: 向量数据库用于存储和检索高维向量，常用于语义搜索和 RAG。
---
Q: 什么是 Gradio？
A: Gradio 是一个快速构建 AI Web 应用的 Python 库。
```

### CSV 格式

默认读取前两列：

- 第 1 列：问题
- 第 2 列：答案

## 代码结构

- `app.py`：Gradio 界面入口
- `qa_engine.py`：问答引擎（意图处理 + 简单检索）
- `requirements.txt`：依赖列表
