import requests
import chromadb
from model_config import EMBEDDING_EP_ID,EMBEDDING_URL,API_KEY,MODEL_EP_ID
from openai import OpenAI
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
import os

def chunk_text(text: str, size: int = 220, overlap: int = 40) -> list:
    chunks= []
    start = 0
    while len(text) > start:
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def get_embedding(text: str) -> list:
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": EMBEDDING_EP_ID,
        "input":[{"type": "text","text": text}]
    }
    resp = requests.post(EMBEDDING_URL,headers=headers,json=body,timeout=50)
    resp.raise_for_status()
    data = resp.json()
    return data["data"]["embedding"]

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

# 启动时把全库“门牌号 -> 原文 / 来源标签”读入内存，供混合检索使用
all_data = collection.get()
all_ids = all_data["ids"]
id_to_doc = dict(zip(all_ids, all_data["documents"]))
id_to_meta = dict(zip(all_ids, all_data["metadatas"]))


def hybrid_search(question: str, top_k: int = 4):
    # 路 1：向量检索，拿前 8 名门牌号
    q_vec = get_embedding(question)
    vec_ids = collection.query(query_embeddings=[q_vec], n_results=8)["ids"][0]

    # 路 2：关键词检索（把问题每 2 个字切一截，看在每段原文里出现几次）
    q_lower = question.lower()
    kw_pairs = []
    for cid in all_ids:
        doc_lower = id_to_doc[cid].lower()
        hit = 0
        for i in range(len(q_lower) - 1):
            word = q_lower[i : i + 2]
            if word in doc_lower:
                hit = hit + 1
        kw_pairs.append((hit, cid))

    kw_pairs.sort(reverse=True)
    kw_ids = []
    for hit, cid in kw_pairs[:8]:
        kw_ids.append(cid)

    # RRF 倒数排名融合（k = 60）
    scores = {}
    for rank, cid in enumerate(vec_ids, start=1):
        scores[cid] = 1 / (60 + rank)
    for rank, cid in enumerate(kw_ids, start=1):
        scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)

    rrf_pairs = []
    for cid, score in scores.items():
        rrf_pairs.append((score, cid))
    rrf_pairs.sort(reverse=True)

    docs = []
    metas = []
    for score, cid in rrf_pairs[:top_k]:
        docs.append(id_to_doc[cid])
        metas.append(id_to_meta[cid])
    return docs, metas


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

@app.post("/ask")
def ask(q: Question):
    docs, metas = hybrid_search(q.question, top_k=4)
    context = "\n".join(docs)
    system_prompt = (
        "你是严谨的企业制度与合规问答助手。请严格遵守以下规则：\n"
        "1. 只能根据提供的资料回答，资料中未提及则回复：资料中未找到相关信息。\n"
        "2. 回答必须完整覆盖原文中的数字、时限、限定条件及违规/超额处理后果，不得遗漏。\n"
        "3. 涉及天数、金额计算或跨条款判断时，必须先列出命中的原文条款与分步计算公式，再给出最终结论。\n"
        "4. 若原文已给出弹性/顺延等推算依据，请按实质规则给出明确结论，不要因字面示例过度拒答。"
    )
    user_prompt = f"资料：\n{context}\n\n问题：{q.question}"

    def generate():
        stream = llm_client.chat.completions.create(
            model=MODEL_EP_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

        # 豆包吐完答案后，紧接着把命中的参考来源也吐给前端
        yield "\n\n---\n📌 参考来源：\n"
        for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
            snippet = doc.replace("\n", " ")[:60]
            yield f"{i}. 【{meta['source']}】{snippet}...\n"

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")