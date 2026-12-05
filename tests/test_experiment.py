"""Offline tests for benchmark loading and deterministic metric aggregation."""
from langchain_core.documents import Document

from scripts.run_experiment import load_inputs, score_result, summarize


def test_squad_benchmark_has_fixed_answerable_and_unanswerable_counts():
    cases = load_inputs()

    assert len(cases) == 100
    assert sum(case["answerable"] for case in cases) == 80
    assert sum(not case["answerable"] for case in cases) == 20
    assert all(case["expected_sources"] for case in cases if case["answerable"])
    assert all(not case["expected_sources"] for case in cases if not case["answerable"])


def test_metrics_score_exact_match_and_source_hit():
    case = {
        "id": "SQ01",
        "question": "段落提供了什么答案？",
        "answerable": True,
        "expected_sources": ["passage-1"],
        "gold_answers": ["答案"],
    }
    result = score_result(
        case,
        {
            "strategy": "baseline",
            "answer": "答案",
            "fallback": False,
            "relevant_docs": [
                Document(
                    page_content="参考段落",
                    metadata={
                        "source_path": "passage-1",
                        "filename": "passage-1",
                    },
                )
            ],
            "retry_count": 0,
            "elapsed_ms": 10,
            "llm_calls": 1,
            "input_tokens": 20,
            "output_tokens": 5,
        },
    )

    assert result["source_hit"]
    assert result["answer_exact_match"] is True
    assert result["answer_char_f1"] == 1
    assert result["refusal_correct"]


def test_unanswerable_case_scores_refusal_without_answer_metrics():
    result = score_result(
        {
            "id": "SQ-NA",
            "question": "段落没有答案的问题",
            "answerable": False,
            "expected_sources": [],
            "gold_answers": [],
        },
        {
            "strategy": "baseline",
            "answer": "根据现有资料，我无法回答这个问题。",
            "fallback": True,
            "relevant_docs": [],
            "retry_count": 0,
            "elapsed_ms": 10,
            "llm_calls": 1,
            "input_tokens": 20,
            "output_tokens": 5,
        },
    )

    assert result["source_hit"] is None
    assert result["answer_exact_match"] is None
    assert result["answer_char_f1"] is None
    assert result["refusal_correct"]


def test_summary_aggregates_experiment_costs():
    rows = [
        {
            "answerable": True,
            "source_hit": True,
            "answer_exact_match": 1,
            "answer_char_f1": 1,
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
            "answer_exact_match": None,
            "answer_char_f1": None,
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
    assert summary["answer_exact_match"] == 1
    assert summary["answer_char_f1"] == 1
    assert summary["refusal_accuracy"] == 1
    assert summary["mean_elapsed_ms"] == 150
