"""Compare baseline RAG with dual-reflection RAG on the fixed benchmark."""
import argparse
import asyncio
import csv
import json
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEEPSEEK_API_KEY
from kb_core.ingest import load_jsonl_corpus

BENCHMARK_PATH = PROJECT_ROOT / "data" / "squad" / "rag_test_100.jsonl"
CORPUS_PATH = PROJECT_ROOT / "data" / "squad" / "knowledge_corpus.jsonl"
STRATEGIES = ("baseline", "dual_reflection")


def load_inputs():
    cases = [
        json.loads(line)
        for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus = load_jsonl_corpus(CORPUS_PATH)
    corpus_ids = {item["doc_id"] for item in corpus}
    ids = set()
    for case in cases:
        required_fields = {
            "id",
            "question",
            "context_source_id",
            "expected_source_id",
            "gold_answers",
            "is_unanswerable",
        }
        missing = required_fields - case.keys()
        if missing:
            raise ValueError(f"{case.get('id', '<unknown>')} missing {sorted(missing)}")
        if case["id"] in ids:
            raise ValueError(f"Duplicate benchmark id: {case['id']}")
        ids.add(case["id"])
        if not isinstance(case["is_unanswerable"], bool):
            raise ValueError(f"{case['id']}: is_unanswerable must be boolean")
        answerable = not case["is_unanswerable"]
        if case["context_source_id"] not in corpus_ids:
            raise ValueError(f"{case['id']}: context is absent from the retrieval corpus")
        if answerable and (
            not case["gold_answers"]
            or case["expected_source_id"] not in corpus_ids
            or case["expected_source_id"] != case["context_source_id"]
        ):
            raise ValueError(f"{case['id']}: invalid answer or expected source")
        if not answerable and (case["gold_answers"] or case["expected_source_id"]):
            raise ValueError(f"{case['id']}: unanswerable item has a gold answer/source")
        case["answerable"] = answerable
        case["expected_sources"] = (
            [case["expected_source_id"]] if answerable else []
        )
    answerable_count = sum(case["answerable"] for case in cases)
    if len(cases) != 100 or answerable_count != 80:
        raise ValueError(
            f"Expected 100 cases (80 answerable, 20 unanswerable); "
            f"found {len(cases)} ({answerable_count} answerable)"
        )
    return cases


def _normalize_answer(text: str) -> str:
    return "".join(
        char.lower()
        for char in text
        if char.isalnum() and not unicodedata.category(char).startswith("Z")
    )


def _character_f1(prediction: str, reference: str) -> float:
    predicted = list(_normalize_answer(prediction))
    expected = list(_normalize_answer(reference))
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision = common / len(predicted)
    recall = common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_result(case: dict, result: dict) -> dict:
    retrieved = {
        doc.metadata.get("source_path", doc.metadata.get("filename", ""))
        for doc in result.get("relevant_docs", [])
    }
    expected_sources = set(case["expected_sources"])
    source_hit = (
        bool(retrieved.intersection(expected_sources)) if case["answerable"] else None
    )
    gold_answers = case.get("gold_answers") or (
        [case["gold_answer"]] if case.get("gold_answer") else []
    )
    answer = result["answer"]
    answer_exact_match = (
        max(
            _normalize_answer(answer) == _normalize_answer(gold)
            for gold in gold_answers
        )
        if case["answerable"]
        else None
    )
    answer_char_f1 = (
        max(_character_f1(answer, gold) for gold in gold_answers)
        if case["answerable"]
        else None
    )
    return {
        "benchmark_id": case["id"],
        "question": case["question"],
        "strategy": result["strategy"],
        "answerable": case["answerable"],
        "answer": result["answer"],
        "fallback": result["fallback"],
        "refusal_correct": result["fallback"] == (not case["answerable"]),
        "source_hit": source_hit,
        "answer_exact_match": answer_exact_match,
        "answer_char_f1": answer_char_f1,
        "retrieved_sources": sorted(retrieved),
        "retry_count": result["retry_count"],
        "elapsed_ms": result["elapsed_ms"],
        "llm_calls": result["llm_calls"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
    }


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    return {
        "samples": len(rows),
        "answerable_samples": len(answerable),
        "source_hit_rate": (
            sum(row["source_hit"] for row in answerable) / len(answerable)
        ),
        "answer_exact_match": (
            sum(row["answer_exact_match"] for row in answerable) / len(answerable)
        ),
        "answer_char_f1": (
            sum(row["answer_char_f1"] for row in answerable) / len(answerable)
        ),
        "refusal_accuracy": sum(row["refusal_correct"] for row in rows) / len(rows),
        "answerable_fallback_rate": (
            sum(row["fallback"] for row in answerable) / len(answerable)
        ),
        "mean_elapsed_ms": sum(row["elapsed_ms"] for row in rows) / len(rows),
        "mean_llm_calls": sum(row["llm_calls"] for row in rows) / len(rows),
        "mean_total_tokens": sum(
            row["input_tokens"] + row["output_tokens"] for row in rows
        )
        / len(rows),
    }


async def run(cases: list[dict]) -> list[dict]:
    from kb_core.vector_store import VectorStoreManager
    from rag.chain import RAGChain

    chain = RAGChain(VectorStoreManager())
    rows = []
    for index, case in enumerate(cases):
        order = STRATEGIES if index % 2 == 0 else tuple(reversed(STRATEGIES))
        for strategy in order:
            result = await chain.query(case["question"], strategy)
            rows.append(score_result(case, {"strategy": strategy, **result}))
            print(f"{strategy}: {case['id']} complete")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the benchmark and corpus without loading models or calling APIs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    args = parser.parse_args()
    cases = load_inputs()
    answerable_count = sum(case["answerable"] for case in cases)
    print(
        f"Validated {len(cases)} cases "
        f"({answerable_count} answerable, "
        f"{len(cases) - answerable_count} source-annotated unanswerable)."
    )
    if args.validate_only:
        return
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "sk-your-api-key-here":
        raise ValueError("Set DEEPSEEK_API_KEY in .env before running the paid experiment.")

    rows = asyncio.run(run(cases))
    summary = {
        strategy: summarize([row for row in rows if row["strategy"] == strategy])
        for strategy in STRATEGIES
    }
    output_dir = args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump({"summary": summary, "results": rows}, file, ensure_ascii=False, indent=2)
    with (output_dir / "results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
