import json
import re
from rag_single import collection, get_embedding, llm_client, MODEL_EP_ID
from eval_utils import build_record, build_error_record, save_and_print_report

# 1. 启动时先把数据库里所有片段的“门牌号”和“原文”读出来
all_data = collection.get()
all_ids = all_data["ids"]
id_to_doc = dict(zip(all_ids, all_data["documents"]))


def hybrid_search(question: str, top_k: int = 4) -> list:
    # 路 1：向量检索，拿前 8 名门牌号
    q_vec = get_embedding(question)
    vec_ids = collection.query(query_embeddings=[q_vec], n_results=8)["ids"][0]

    # 路 2：最直白的关键词打分（把问题每 2 个字切一截，看在原文里出现几次）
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

    # 按命中次数从高到低排，取出前 8 名门牌号
    kw_pairs.sort(reverse=True)
    kw_ids = []
    for hit, cid in kw_pairs[:8]:
        kw_ids.append(cid)

    # 融合：RRF 计分本（你刚填好的核心 2 步）
    scores = {}
    for rank, cid in enumerate(vec_ids, start=1):
        scores[cid] = 1 / (60 + rank)

    for rank, cid in enumerate(kw_ids, start=1):
        scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)

    # 按 RRF 总分从高到低排，取出前 top_k 名门牌号对应的原文
    rrf_pairs = []
    for cid, score in scores.items():
        rrf_pairs.append((score, cid))
    rrf_pairs.sort(reverse=True)

    docs = []
    for score, cid in rrf_pairs[:top_k]:
        docs.append(id_to_doc[cid])
    return docs


def run_rag(question: str):
    docs = hybrid_search(question, top_k=4)
    context = "\n".join(docs)
    system_prompt = (
        "你是严谨的企业制度与合规问答助手。请严格遵守以下规则：\n"
        "1. 只能根据提供的资料回答，资料中未提及则回复：资料中未找到相关信息。\n"
        "2. 回答必须完整覆盖原文中的数字、时限、限定条件及违规/超额处理后果，不得遗漏。\n"
        "3. 涉及天数、金额计算或跨条款判断时，必须先列出命中的原文条款与分步计算公式，再给出最终结论。\n"
        "4. 若原文已给出弹性/顺延等推算依据，请按实质规则给出明确结论，不要因字面示例过度拒答。"
    )
    user_prompt = (
        f"\n资料：{context}\n"
        f"问题：{question}\n"
    )
    resp = llm_client.chat.completions.create(
        model=MODEL_EP_ID,
        messages=[{"role": "system", "content": system_prompt},{"role": "user", "content": user_prompt}],
        temperature=0.1,
    )

    answer = resp.choices[0].message.content
    return docs, answer

def judge_answer(question: str, docs: list, rag_answer: str, ground_truth: str) -> dict:
    context = "\n--\n".join(docs)
    judge_prompt = f"""你是严格的 RAG 系统评测裁判。请根据以下信息逐项打分（只能打 0 或 1），且只输出一个合法 JSON，不要任何多余文字：

问题：{question}
检索到的原文片段：
{context}
RAG 系统回答：{rag_answer}
标准答案：{ground_truth}

打分规则：
1. context_recall（0或1）：如果标准答案是“资料中未找到相关信息”，只要原文确实没提就给 1；否则看检索到的原文是否包含得出标准答案所需的全部关键信息。
2. faithfulness（0或1）：RAG 回答是否严格忠实于检索到的原文，没有编造原文不存在的数字或条款？无幻觉给 1，有编造给 0。
3. correctness（0或1）：RAG 回答的核心结论与标准答案是否一致（包括该拒答时正确拒答）？一致给 1，遗漏关键信息或答错给 0。
4. reason：用一句话简短说明得分或扣分原因。

严格输出 JSON 格式：
{{"context_recall": 1, "faithfulness": 1, "correctness": 1, "reason": "..."}}"""

    resp = llm_client.chat.completions.create(
        model=MODEL_EP_ID,
        messages=[{"role":"user", "content":judge_prompt}],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content or ""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError(f"裁判未返回合法JSON：{raw}")
    return json.loads(match.group(0))

if __name__ == "__main__":
    with open("./eval_data/eval_dataset_30.json", encoding="utf-8") as f:
        dataset = json.load(f)

    results = []
    for item in dataset:
        try:
            # 【填空 1】调用 run_rag，传入当前题目的问题 item["question"]
            docs, answer = run_rag(item["question"])
            # 【填空 2】调用 judge_answer，依次传入 item["question"], docs, answer, item["ground_truth"]
            score = judge_answer(item["question"], docs, answer, item["ground_truth"])
            results.append(build_record(item, docs, answer, score))
        # 【填空 3】接住任意异常，并把异常起名叫 e（注意保留行尾冒号）
        except Exception as e:
            results.append(build_error_record(item, e))

    # save_and_print_report(results, "./eval_data/baseline_report_v1.json")
    # save_and_print_report(results, "./eval_data/baseline_report_v2.json")
    save_and_print_report(results, "./eval_data/baseline_report_v3_hybrid.json")