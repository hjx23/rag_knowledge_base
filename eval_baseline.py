import json
from rag_single import collection, get_embedding, llm_client, MODEL_EP_ID

def run_rag(question: str):
    q_vec = get_embedding(question)
    results = collection.query(
        query_embeddings=[q_vec],
        n_results=3,
    )
    docs = results["documents"][0]#拿到的列表
    context = "\n".join(docs)
    prompt = (                                                           # [旧]
        "你是一个企业制度与合规知识库问答助手。请只根据下面提供的资料回答问题，"
        "如果资料里没有答案，就回答：资料中未找到相关信息。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{question}\n\n"
        "答案："
    )
    resp = llm_client.chat.completions.create(
        model=MODEL_EP_ID,
        messages=[{"role":"user","content":prompt}],
        temperature=0.1,
    )
    answer = resp.choices[0].message.content
    return docs, answer

if __name__ == "__main__":
    with open("./eval_data/eval_dataset_30.json", encoding="utf-8") as f:
        dataset = json.load(f)

    #先只拿前3题试跑，确认零报错！
    for item in dataset[:3]:
        docs, answer = run_rag(item["question"])
        print(f"\n[{item['id']}] 问：{item['question']}")
        print(f"RAG答：{answer}")
        print(f"标答：{item['ground_truth']}")