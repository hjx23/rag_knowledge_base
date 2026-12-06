import requests
import chromadb
from model_config import EMBEDDING_EP_ID,EMBEDDING_URL,API_KEY,MODEL_EP_ID
from openai import OpenAI
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse

with open("./docs/test.txt", encoding="utf-8") as f:
    DOCUMENT = f.read()

def chunk_text(text: str, size: int = 70, overlap: int = 10) -> list:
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
db_client = chromadb.PersistentClient("./chroma_db")
collection = db_client.get_or_create_collection(name="rag_docs_test",metadata={"hnsw:space" : "cosine"})
if collection.count() == 0:
    chunks = chunk_text(DOCUMENT)
    embeddings = [get_embedding(c) for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    results = collection.upsert(documents=chunks,embeddings=embeddings,ids=ids)

llm_client = OpenAI(api_key=API_KEY,base_url="https://ark.cn-beijing.volces.com/api/v3")

app = FastAPI()

@app.get("/")
def index():
    return FileResponse("./index_stream.html")

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Question):
    q_vec = get_embedding(q.question)
    results = collection.query(query_embeddings=[q_vec], n_results=3)
    context = "\n".join(results["documents"][0])
    prompt = (
        "你是一个知识库问答助手。请只根据下面提供的资料回答问题，"
        "如果资料里没有答案，就回答：资料中未找到相关信息。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{q.question}\n\n"
        "答案："
    )

    def generate():
        stream = llm_client.chat.completions.create(
            model=MODEL_EP_ID,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")