import requests
import chromadb
from model_config import EMBEDDING_EP_ID,EMBEDDING_URL,API_KEY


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
        "input":[{"type": "text","text": text}]#类型不太确定
    }
    resp = requests.post(EMBEDDING_URL,headers=headers,json=body,timeout=50)#body标红了
    resp.raise_for_status()
    data = resp.json()#不到取什么了
    return data["data"]["embedding"]

#入库
client = chromadb.PersistentClient("./chroma_db")
collection = client.get_or_create_collection(name="rag_docs_test",metadata={"hnsw:space" : "cosine"})
if collection.count() == 0:
    chunks = chunk_text(DOCUMENT)
    embeddings = [get_embedding(c) for c in chunks]
    #ids = [f"ids_{i}" for i in enumerate(chunks)]   enumerate是生成元组
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    results = collection.upsert(documents=chunks,embeddings=embeddings,ids=ids)
    print("库里有", collection.count(), "条")

#检索
question = "红楼梦的作者是谁"
q_vec = get_embedding(question)
results = collection.query(query_embeddings=[q_vec],n_results=3)#还要取数据吗？
for i, doc in enumerate(results["documents"][0]):
    print(i + 1, doc[:40])