"""Compare baseline RAG with dual-reflection RAG on the fixed benchmark."""
import argparse
import asyncio
import csv
import json
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEEPSEEK_API_KEY

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark.jsonl"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
STRATEGIES = ("baseline", "dual_reflection")


def load_inputs():
    cases = [
        json.loads(line)
        for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    manifest_files = {item["file"] for item in manifest["documents"]}
    corpus_files = {path.name for path in CORPUS_DIR.glob("*.md")}
    if manifest_files != corpus_files:
        raise ValueError("Corpus Markdown files do not match manifest.json")

    required_fields = {
        "id",
        "question",
        "answerable",
        "expected_sources",
        "required_facts",
    }
    ids = set()
    for case in cases:
        missing = required_fields - case.keys()
        if missing:
            raise ValueError(f"{case.get('id', '<unknown>')} missing {sorted(missing)}")
        if case["id"] in ids:
            raise ValueError(f"Duplicate benchmark id: {case['id']}")
        ids.add(case["id"])
        if not isinstance(case["answerable"], bool):
            raise ValueError(f"{case['id']}: answerable must be boolean")
        if not set(case["expected_sources"]).issubset(corpus_files):
            raise ValueError(f"{case['id']}: expected source is absent from corpus")
    if not cases:
        raise ValueError("Benchmark is empty")
    return cases


def score_result(case: dict, result: dict) -> dict:
    retrieved = {
        doc.metadata.get("filename", "")
        for doc in result.get("relevant_docs", [])
    }
    expected_sources = set(case["expected_sources"])
    source_hit = (
        bool(retrieved.intersection(expected_sources)) if case["answerable"] else None
    )
    facts = case["required_facts"]
    normalized_answer = result["answer"].casefold()
    matched_facts = sum(fact.casefold() in normalized_answer for fact in facts)
    return {
        "benchmark_id": case["id"],
        "question": case["question"],
        "strategy": result["strategy"],
        "answerable": case["answerable"],
        "answer": result["answer"],
        "fallback": result["fallback"],
        "refusal_correct": result["fallback"] == (not case["answerable"]),
        "source_hit": source_hit,
        "fact_coverage": matched_facts / len(facts) if facts else None,
        "matched_facts": matched_facts,
        "required_fact_count": len(facts),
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
        "required_fact_coverage": (
            sum(row["fact_coverage"] for row in answerable) / len(answerable)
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
        f"({answerable_count} answerable, {len(cases) - answerable_count} out of scope)."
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
