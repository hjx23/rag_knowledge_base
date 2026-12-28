import json
import re
from rag_single import collection, get_embedding, llm_client, MODEL_EP_ID
from eval_utils import build_record, build_error_record, save_and_print_report

def run_rag(question: str):
    q_vec = get_embedding(question)
    results = collection.query(
        query_embeddings=[q_vec],
        n_results=3,
    )
    docs = results["documents"][0] #拿到的列表
    context = "\n".join(docs)
    # prompt = (                                                           # [旧]
    #     "你是一个企业制度与合规知识库问答助手。请只根据下面提供的资料回答问题，"
    #     "如果资料里没有答案，就回答：资料中未找到相关信息。\n\n"
    #     f"资料：\n{context}\n\n"
    #     f"问题：{question}\n\n"
    #     "答案："
    # )
    # resp = llm_client.chat.completions.create(
    #     model=MODEL_EP_ID,
    #     messages=[{"role":"user","content":prompt}],
    #     temperature=0.1,
    # )
    system_prompt = (
        "你是严谨的企业制度与合规问答助手。请严格遵守以下规则：\n"
        "1. 只能根据提供的资料回答，资料中未提及则回复：资料中未找到相关信息。\n"
        "2. 回答必须完整覆盖原文中的数字、时限、限定条件及违规/超额处理后果，不得遗漏。\n"
        "3.涉及天数、金额计算或跨条款判断时，必须先列出命中的原文条款与分步计算公式，再给出最终结论。 "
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

    #save_and_print_report(results, "./eval_data/baseline_report_v1.json")
    save_and_print_report(results, "./eval_data/baseline_report_v2.json")