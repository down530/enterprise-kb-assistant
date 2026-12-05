"""Offline tests for benchmark loading and deterministic metric aggregation."""
from langchain_core.documents import Document

from scripts.run_experiment import load_inputs, score_result, summarize


def test_fixed_benchmark_has_answerable_and_out_of_scope_cases():
    cases = load_inputs()

    assert len(cases) == 35
    assert sum(case["answerable"] for case in cases) == 28
    cases_by_id = {case["id"]: case for case in cases}
    assert cases_by_id["HR01"]["expected_sources"] == [
        "enterprise_hr/labor_contract_law.md"
    ]
    assert cases_by_id["HR10"]["answerable"] is False


def test_metrics_score_source_facts_and_correct_refusal():
    case = {
        "id": "AL01",
        "question": "何时享受年休假？",
        "answerable": True,
        "expected_sources": ["policy.md"],
        "required_facts": ["满12个月", "年休假"],
    }
    result = score_result(
        case,
        {
            "strategy": "baseline",
            "answer": "连续工作满12个月后享受年休假。",
            "fallback": False,
            "relevant_docs": [
                Document(page_content="制度", metadata={"filename": "policy.md"})
            ],
            "retry_count": 0,
            "elapsed_ms": 10,
            "llm_calls": 1,
            "input_tokens": 20,
            "output_tokens": 5,
        },
    )

    assert result["source_hit"]
    assert result["fact_coverage"] == 1
    assert result["refusal_correct"]


def test_summary_aggregates_experiment_costs():
    rows = [
        {
            "answerable": True,
            "source_hit": True,
            "fact_coverage": 1,
            "refusal_correct": True,
            "fallback": False,
            "elapsed_ms": 100,
            "llm_calls": 1,
            "input_tokens": 20,
            "output_tokens": 5,
        },
        {
            "answerable": False,
            "source_hit": None,
            "fact_coverage": None,
            "refusal_correct": True,
            "fallback": True,
            "elapsed_ms": 200,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    ]

    summary = summarize(rows)

    assert summary["source_hit_rate"] == 1
    assert summary["refusal_accuracy"] == 1
    assert summary["mean_elapsed_ms"] == 150
