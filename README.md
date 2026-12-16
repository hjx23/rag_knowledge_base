# 企业 SOP 与合规文档智能助手（RAG 知识库问答）

> **公网在线演示**：http://123.56.175.77:8000 （阿里云 Ubuntu 24.04 · FastAPI 流式吐字 · 手机 4G 可直接体验）

基于本地私有企业规章/SOP 文档库的端到端 RAG（检索增强生成）问答系统：多文档切分与出处标注 → 向量化存入 Chroma → 语义检索 Top-K → Context Engineering 防幻觉提示词 → FastAPI 流式推送与原文引用溯源。

这是「AI 应用开发」核心旗舰项目，完整验证了 RAG 六步链路（Load → Transform → Embed → Store → Retrieve → Generate），并保留 **原生手写版（`rag_single.py` / `main.py`）+ LangChain 版（`lc_rag.py`）双实现**，清晰对比「框架帮你省了什么、又藏了什么坑」。

## 核心功能

- **多文档企业 SOP 知识库 + 引用溯源**：批量加载 `eval_data/sop_docs/` 下多份规章制度（考勤休假 / 差旅报销 / 信息安全），入库时通过 Chroma `metadatas` 绑定每块原文的文件来源，流式回答末尾自动附上 `📌 参考来源` 摘要，解决企业场景“AI 回答不可核验”的痛点
- **端到端流式输出（Streaming）**：基于 FastAPI `StreamingResponse` + Python 生成器 `yield` 对接豆包流式 API（处理 `choices` 判空与推理模型 `delta.content` 过滤）；前端通过 `ReadableStream (getReader)` + `TextDecoder` 实现打字机式分段吐字与首字延迟（TTFT）监控
- **手写版 + LangChain 版双实现**：先用纯 Python + `chromadb` 从零实现，再用 LangChain 重写对比框架边界
- **自定义 Embedding 适配器**：豆包多模态 embedding 接口与 `OpenAIEmbeddings` 不兼容，继承 `Embeddings` 基类封装 `DoubaoEmbeddings`
- **防重复入库与防幻觉约束**：向量库 `count() == 0` 才建索引，Prompt 强约束越界问题如实拒答
- **30 题离线评测集就绪**：`eval_data/eval_dataset_30.json` 覆盖直接事实、易混淆条款、跨条款推理及防幻觉陷阱题（供下一阶段 `ragas` 评测调优）

## Context Engineering（上下文工程）设计取舍

本项目显性控制“给模型什么信息、给多少、故意不给什么”：

| 决策项 | 当前参数 / 策略 | 工程取舍理由 |
| --- | --- | --- |
| **切片粒度 (`chunk_size`)** | 从早期短文本 `70` 调优至 **`220`** | 企业 SOP 单条条款通常 150–250 字；过小会把条款切碎丢语义，过大（如 2000）会混入无关条款稀释向量语义、降低回答准确度 |
| **重叠窗口 (`overlap`)** | **`40`**（非 `0`） | 防止切分边界把关键条款拦腰截断丢失语义；同时避免重叠过大造成召回重复、挤占 `top-k` 名额 |
| **召回数量 (`top-k`)** | **`3`** | 取 `1` 容易遗漏跨条款推理所需信息；取 `10` 会引入过多无关噪声、增加延迟与 token 消耗；`3` 在召回完整度与信噪比间取得平衡 |
| **上下文内容取舍** | 仅放「角色与拒答约束 + Top-3 原文 + 问题」 | **故意不塞入全量文档**（避免 token 成本飙升、首字延迟变长与注意力稀释）；明确要求资料外问题回复“资料中未找到相关信息” |
| **引用溯源 (`metadatas`)** | 入库绑定 `{"source": filename}` | 回答后附带来源文件名与原文预览，支持业务人员快速回溯制度原文核对 |

## 技术栈

- Python
- Chroma（向量数据库）
- LangChain（loader / splitter / embeddings / chroma / openai）
- FastAPI + Uvicorn（网页接口）
- 火山方舟（豆包）API（对话 + 向量化）

## 项目结构

| 文件 | 作用 | 角色 |
|---|---|---|
| `mini1.py` | 文本向量化（`get_embedding`，调豆包 embedding 接口） | 工具函数，被复用 |
| `mini2.py` | 手写余弦相似度（`cosine`，理解向量检索底层） | 学习练习 |
| `mini3.py` | Chroma 存取检索演示（建库、`upsert`、`query`） | 学习练习 |
| `mini4.py` | 切分（`chunk_text`）+ 生成答案（`get_answer`） | 工具函数，被复用 |
| `rag_single.py` | **流式旗舰版成品**：多份企业 SOP 入库 + `metadatas` 引用溯源 + FastAPI `StreamingResponse` 流式问答（`uvicorn rag_single:app`） | 线上主入口 |
| `index_pro.html` | 企业级流式前端页（气泡对话、一键示例问题、TTFT 首字延迟统计、停止生成） | 线上前端 |
| `index_stream.html` | 极简流式前端页（学习 `fetch POST` + `getReader` + `TextDecoder` 原理用） | 学习对照 |
| `eval_data/` | 3 份脱敏通用企业 SOP 文档 + 30 题评测集（JSON / Markdown） | 数据与评测 |
| `main.py` | **早期手写版**：同步 GET 网页问答（`uvicorn main:app` 启动） | 历史对照 |
| `lc_rag.py` | **LangChain 版成品**：框架重写 RAG（`python lc_rag.py` 启动） | 成品入口 |
| `model_config.py` | API 配置（含密钥，不提交，已被 .gitignore 忽略） | 配置 |
| `model_config.example.py` | 配置模板（占位符，可提交） | 配置模板 |
| `requirements.txt` | 依赖清单 | 配置 |
| `docs/test.txt` | 本地知识库文档 | 数据 |

## 双版本说明

这是本项目的核心价值：**同一个 RAG，两套实现**。

| RAG 步骤 | 手写版（main.py + mini*.py） | LangChain 版（lc_rag.py） |
|---|---|---|
| Load 读文档 | `with open(...)` + `f.read()` | `TextLoader` + `.load()` |
| Transform 切分 | `chunk_text()`（硬切 70 字） | `RecursiveCharacterTextSplitter`（按分隔符软切） |
| Embed 向量化 | `get_embedding()` | 自定义 `DoubaoEmbeddings` |
| Store 入库 | `collection.upsert()` | `Chroma.from_documents()` |
| Retrieve 检索 | `collection.query()` + 问题向量化 | `retriever.invoke()` |
| Generate 生成 | `get_answer()`（手写 requests） | `llm.invoke()` |

**结论**：LangChain 帮你省了拼 prompt、发请求、问题向量化这些重复劳动，但也**藏了坑**（比如 `from_documents` 不自动去重）。先手写、再用框架，才能看清它到底帮你做了什么、又替你挡了什么。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

把 `model_config.example.py` 复制一份，重命名为 `model_config.py`，填入：

```python
API_KEY = "你的密钥"                # 火山方舟 API Key
MODEL_EP_ID = "模型编号"            # 对话模型接入点 ID（ep-xxx）
EMBEDDING_EP_ID = "embedding模型名"  # 向量模型名
```

### 3. 准备文档

在 `docs/` 下放一个 `test.txt`，写你想让 AI 回答的资料。

### 4. 运行（两个入口任选）

**流式旗舰版（线上主入口）：**

```bash
uvicorn rag_single:app --host 0.0.0.0 --port 8000
```

浏览器打开：`http://127.0.0.1:8000`（内置 4 个企业 SOP 示例问题与防幻觉测试按钮）

**LangChain 版（命令行问答）：**

```bash
python lc_rag.py
```

## 踩坑记录

- **重复入库**：LangChain 的 `Chroma.from_documents` 每次运行都追加、不自动去重，同一文档反复跑会堆出重复向量（实测 3 条变 6 条）。解法：先查 `count() == 0`，空库才入库。手写版反而天生有这层保护。
- **temperature 默认是 None，不是 0.7**：不传（或传 None）时 LangChain 不会把这个字段放进请求，交给服务端默认，等于失控。RAG 要控幻觉，必须显式设 `temperature=0.1`。
- **为什么必须自定义 `DoubaoEmbeddings`**：豆包 embedding 走多模态路径，现成的 `OpenAIEmbeddings` 写死了 OpenAI 的地址和格式，接不上。解法：继承 `Embeddings` 基类，实现 `embed_documents`（批量）和 `embed_query`（单个）两个方法，内部调自己的 `get_embedding`。
- **LangChain 用 `**kwargs` 藏参数**：`ChatOpenAI`、`RecursiveCharacterTextSplitter` 的很多参数 IDE 提示里看不见、还会标黄（比如 `chunk_size`、`model`），但实际是合法的——因为字段藏在父类、经 `**kwargs` 转手。判官永远是「跑一下看报不报错」，不是黄线。

## 后续计划

- 补一个 Function Calling / Agent 小 Demo（模型判断是否调工具、拿到结果再回答）
- 检索进阶：相似度阈值、MMR
- 用 LCEL 链式写法重构
