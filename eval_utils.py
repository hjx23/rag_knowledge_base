"""评测胶水工具箱（由导师封装）：负责格式化单题记录、汇总 3 项指标、打印错题并导出 JSON 报告。"""
import json
import os
from collections import defaultdict
from datetime import datetime


def build_record(item: dict, docs: list, answer: str, score: dict) -> dict:
    """把单题的回答和裁判打分组装成统一格式，并打印进度。"""
    rec = {
        "id": item["id"],
        "category": item.get("category", "未分类"),
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "rag_answer": answer,
        "retrieved_docs": docs,
        "context_recall": int(score.get("context_recall", 0)),
        "faithfulness": int(score.get("faithfulness", 0)),
        "correctness": int(score.get("correctness", 0)),
        "reason": score.get("reason", ""),
        "error": None,
    }
    print(
        f"[{rec['id']}][{rec['category']}] "
        f"召回:{rec['context_recall']} 忠实:{rec['faithfulness']} 正确:{rec['correctness']} | "
        f"{rec['reason']}"
    )
    return rec


def build_error_record(item: dict, err: Exception) -> dict:
    """单题报错时的兜底记录，保证整套 30 题脚本不会中途崩掉。"""
    rec = {
        "id": item["id"],
        "category": item.get("category", "未分类"),
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "rag_answer": "",
        "retrieved_docs": [],
        "context_recall": 0,
        "faithfulness": 0,
        "correctness": 0,
        "reason": f"运行异常：{err}",
        "error": str(err),
    }
    print(f"[{rec['id']}] ⚠️ 本题异常已跳过：{err}")
    return rec


def save_and_print_report(results: list, output_path: str = "./eval_data/baseline_report_v1.json") -> dict:
    """计算总分、分题型得分、错题清单，打印看板并写入 JSON 文件。"""
    total = len(results)
    valid = [r for r in results if not r.get("error")]
    err_count = total - len(valid)

    def pct(items: list, key: str) -> float:
        if not items:
            return 0.0
        return round(sum(r[key] for r in items) / len(items) * 100, 1)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": total,
        "error_count": err_count,
        "overall": {
            "context_recall": pct(results, "context_recall"),
            "faithfulness": pct(results, "faithfulness"),
            "correctness": pct(results, "correctness"),
        },
        "by_category": {},
    }

    groups = defaultdict(list)
    for r in results:
        groups[r["category"]].append(r)

    for cat, items in groups.items():
        summary["by_category"][cat] = {
            "count": len(items),
            "context_recall": pct(items, "context_recall"),
            "faithfulness": pct(items, "faithfulness"),
            "correctness": pct(items, "correctness"),
        }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    report = {"summary": summary, "details": results}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 55)
    print(f"📊 RAG 30 题基线评测汇总（共 {total} 题，异常 {err_count} 题）")
    print("=" * 55)
    o = summary["overall"]
    print(
        f"总计 -> 召回率(Context Recall): {o['context_recall']}% | "
        f"忠实度(Faithfulness): {o['faithfulness']}% | "
        f"正确率(Correctness): {o['correctness']}%"
    )
    print("-" * 55)
    for cat, st in summary["by_category"].items():
        print(
            f"  [{cat}({st['count']}题)] "
            f"召回:{st['context_recall']}%  忠实:{st['faithfulness']}%  正确:{st['correctness']}%"
        )

    wrong = [r for r in results if r["correctness"] == 0]
    print("-" * 55)
    print(f"❌ 错题清单（共 {len(wrong)} 题）：")
    for r in wrong:
        tag = "没捞到资料" if r["context_recall"] == 0 else ("模型瞎编/没守规矩" if r["faithfulness"] == 0 else "捞到了但答歪/漏信息")
        print(f"  - {r['id']} [{r['category']}][{tag}]：{r['reason']}")
    print("=" * 55)
    print(f"✅ 完整报告已保存至：{output_path}\n")
    return report
