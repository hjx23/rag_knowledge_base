# RAG 知识库问答

基于本地 txt 知识库的 RAG（检索增强生成）问答系统：把文档切分成块 → 向量化 → 存入 Chroma 向量库，提问时检索最相关的片段，交给大模型生成答案。

这是「AI 应用工程师」学习路线的第 4 个项目，验证 RAG 完整六步链路（Load → Transform → Embed → Store → Retrieve → Generate），并用 **LangChain 重写了手写版**，对比「框架帮你省了什么、又藏了什么坑」。

## 功能

- **手写版 + LangChain 版双实现**：先用纯 Python + chromadb 从零实现 RAG，再用 LangChain 重写一遍，看清框架的边界
- **自定义 Embedding 适配器**：豆包 embedding 走多模态路径，现成的 `OpenAIEmbeddings` 接不上，自己继承 `Embeddings` 基类包了一层
- **去重保护**：向量库为空才入库，避免重复运行反复追加
- **网页问答 + 命令行问答**两个入口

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
| `main.py` | **手写版成品**：FastAPI 网页问答（`uvicorn main:app` 启动） | 成品入口 |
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

**手写版（网页问答）：**

```bash
uvicorn main:app --reload
```

浏览器打开：`http://127.0.0.1:8000/ask?question=红楼梦是谁写的`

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
