import requests
import chromadb
from model_config import EMBEDDING_EP_ID,EMBEDDING_URL,API_KEY,MODEL_EP_ID
from openai import OpenAI
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
import os

# with open("./docs/test.txt", encoding="utf-8") as f:
#     DOCUMENT = f.read()

def chunk_text(text: str, size: int = 220, overlap: int = 40) -> list:
    chunks= []
    start = 0
    while len(text) > start:
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def get_embedding(text: str) -> list:
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "Application/json"}
    body = {
        "model": EMBEDDING_EP_ID,
        "input":[{"type": "text","text": text}]
    }
    resp = requests.post(EMBEDDING_URL,headers=headers,json=body,timeout=50)
    resp.raise_for_status()
    data = resp.json()
    return data["data"]["embedding"]

#入库
# db_client = chromadb.PersistentClient("./chroma_db")
# collection = db_client.get_or_create_collection(name="rag_docs_test",metadata={"hnsw:space" : "cosine"})
# if collection.count() == 0:
#     chunks = chunk_text(DOCUMENT)
#     embeddings = [get_embedding(c) for c in chunks]
#     ids = [f"chunk_{i}" for i in range(len(chunks))]
#     results = collection.upsert(documents=chunks,embeddings=embeddings,ids=ids)
db_client = chromadb.PersistentClient("./chroma_db")
collection = db_client.get_or_create_collection(name="rag_sop_docs", metadata={"hnsw:space": "cosine"})

if collection.count() == 0:
    sop_dir = "./eval_data/sop_docs"                  # [新] 3 份通用企业 SOP 文件夹
    all_chunks = []                                   # [新] 存所有文件的切片
    all_metadatas = []                                # [新] 存每块对应的来源文件名

    for filename in sorted(os.listdir(sop_dir)):      # [新] 遍历文件夹里的每个文件
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(sop_dir, filename)    # [新] 拼出完整文件路径
        with open(filepath, encoding="utf-8") as f:   # [旧] 读文件
            text = f.read()
        file_chunks = chunk_text(text)                # [旧] 切分
        all_chunks.extend(file_chunks)                # [新] 平铺并进总列表
        # [新] 这份文件切出几块，就配几个 {"source": filename} 出处标签
        all_metadatas.extend([{"source": filename} for _ in file_chunks])

    embeddings = [get_embedding(c) for c in all_chunks]       # [旧]
    ids = [f"chunk_{i}" for i in range(len(all_chunks))]      # [旧]
    collection.upsert(
        documents=all_chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=all_metadatas,                              # [新] 第 4 个参数：把出处存进库！
    )
    print(f"[建索引] 已入库 {len(all_chunks)} 个 SOP 片段")

llm_client = OpenAI(api_key=API_KEY,base_url="https://ark.cn-beijing.volces.com/api/v3")

app = FastAPI()

@app.get("/")
def index():
    return FileResponse("./index_pro.html")
@app.get("/quiz")
def quiz():
    return FileResponse("./quiz.html")

class Question(BaseModel):
    question: str

# @app.post("/ask")
# def ask(q: Question):
#     q_vec = get_embedding(q.question)
#     results = collection.query(query_embeddings=[q_vec], n_results=3)
#     context = "\n".join(results["documents"][0])
#     prompt = (
#         "你是一个知识库问答助手。请只根据下面提供的资料回答问题，"
#         "如果资料里没有答案，就回答：资料中未找到相关信息。\n\n"
#         f"资料：\n{context}\n\n"
#         f"问题：{q.question}\n\n"
#         "答案："
#     )

#     def generate():
#         stream = llm_client.chat.completions.create(
#             model=MODEL_EP_ID,
#             messages=[{"role": "user", "content": prompt}],
#             stream=True,
#         )
#         for chunk in stream:
#             if chunk.choices and chunk.choices[0].delta.content:
#                 yield chunk.choices[0].delta.content

#     return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")
@app.post("/ask")
def ask(q: Question):
    q_vec = get_embedding(q.question)                                    # [旧]
    results = collection.query(query_embeddings=[q_vec], n_results=3)    # [旧]
    docs = results["documents"][0]                                       # [旧] 命中的 3 段原文
    metas = results["metadatas"][0]                                      # [新] 对应的 3 个出处字典
    context = "\n".join(docs)                                            # [旧]
    prompt = (                                                           # [旧]
        "你是一个企业制度与合规知识库问答助手。请只根据下面提供的资料回答问题，"
        "如果资料里没有答案，就回答：资料中未找到相关信息。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{q.question}\n\n"
        "答案："
    )

    def generate():
        stream = llm_client.chat.completions.create(                     # [旧]
            model=MODEL_EP_ID,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in stream:                                             # [旧]
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

        # [新] 豆包吐完答案后，紧接着把命中的 3 条原文出处也吐给前端
        yield "\n\n---\n📌 参考来源：\n"
        for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
            snippet = doc.replace("\n", " ")[:60]                        # 去掉换行，取前 60 字预览
            yield f"{i}. 【{meta['source']}】{snippet}...\n"

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")