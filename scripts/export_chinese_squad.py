"""Export a reproducible 100-example Chinese SQuAD 2.0 RAG benchmark."""
import csv
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "squad"
DATASET_ID = "real-jiakai/chinese-squadv2"
DATASET_REVISION = "5ba5df5f19fe63b5a779a17494b51d6a92c4f54b"
SPLIT = "validation"
SEED = 20261205
ANSWERABLE_COUNT = 80
UNANSWERABLE_COUNT = 20


def _source_id(context: str) -> str:
    digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
    return f"passage_{digest}"


def export_dataset() -> tuple[list[dict], list[dict]]:
    dataset = load_dataset(
        DATASET_ID,
        split=SPLIT,
        revision=DATASET_REVISION,
    )
    answerable = []
    unanswerable = []

    for row in dataset:
        answers = row.get("answers") or {}
        answer_texts = answers.get("text") or []
        context = row.get("context", "")
        is_unanswerable = bool(row.get("is_impossible", False)) or not answer_texts
        item = {
            "id": row["id"],
            "source_dataset": DATASET_ID,
            "source_revision": DATASET_REVISION,
            "source_split": SPLIT,
            "source_title": row.get("title", ""),
            "context": context,
            "question": row.get("question", ""),
            "gold_answer": answer_texts[0] if answer_texts else "",
            "gold_answers": answer_texts,
            "answer_start": answers.get("answer_start") or [],
            "is_unanswerable": is_unanswerable,
            "context_source_id": _source_id(context),
            "expected_source_id": "" if is_unanswerable else _source_id(context),
            "license": "CC BY-SA 4.0",
        }
        (unanswerable if is_unanswerable else answerable).append(item)

    if len(answerable) < ANSWERABLE_COUNT or len(unanswerable) < UNANSWERABLE_COUNT:
        raise RuntimeError(
            "Validation split does not contain enough examples: "
            f"answerable={len(answerable)}, unanswerable={len(unanswerable)}"
        )

    rng = random.Random(SEED)
    selected = rng.sample(answerable, ANSWERABLE_COUNT)
    selected.extend(rng.sample(unanswerable, UNANSWERABLE_COUNT))
    rng.shuffle(selected)

    corpus_by_id = {}
    for item in selected:
        doc_id = _source_id(item["context"])
        corpus_by_id.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "title": item["source_title"],
                "text": item["context"],
                "source_dataset": DATASET_ID,
                "source_revision": DATASET_REVISION,
                "license": "CC BY-SA 4.0",
            },
        )

    return selected, list(corpus_by_id.values())


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_exports(rows: list[dict], corpus: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(OUTPUT_DIR / "rag_test_100.jsonl", rows)
    _write_jsonl(OUTPUT_DIR / "knowledge_corpus.jsonl", corpus)

    csv_path = OUTPUT_DIR / "rag_test_100.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["gold_answers"] = json.dumps(row["gold_answers"], ensure_ascii=False)
            csv_row["answer_start"] = json.dumps(row["answer_start"])
            writer.writerow(csv_row)

    (OUTPUT_DIR / "DATASET_SOURCE_AND_LICENSE.txt").write_text(
        "Dataset: Chinese SQuAD 2.0 (revised, bilingual)\n"
        f"Repository: https://huggingface.co/datasets/{DATASET_ID}\n"
        f"Revision: {DATASET_REVISION}\n"
        f"Split: {SPLIT}\n"
        "License stated by the dataset card: CC BY-SA 4.0\n"
        "License text: https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Attribution: cite this dataset repository, ChineseSquad "
        "(https://github.com/junzeng-pluto/ChineseSquad), and the original "
        "SQuAD 2.0 papers (https://aclanthology.org/D16-1264/ and "
        "https://aclanthology.org/P18-2124/).\n"
        "Share-alike: redistributed adaptations must comply with CC BY-SA 4.0.\n"
        "This export contains 100 selected rows: 80 answerable and 20 "
        "unanswerable according to their source annotations.\n"
        "The contexts are the retrieval corpus. Questions and gold answers are "
        "evaluation data; gold-answer fields are not exported as separate corpus "
        "text, though a passage may naturally contain its answer span.\n"
        "The dataset uses machine translation and machine-assisted revision; "
        "residual errors may remain.\n"
        "Verify the dataset card and license before further redistribution.\n",
        encoding="utf-8",
    )


def main() -> None:
    rows, corpus = export_dataset()
    write_exports(rows, corpus)
    answerable_count = sum(not row["is_unanswerable"] for row in rows)
    print(f"Exported {len(rows)} examples: {answerable_count} answerable, "
          f"{len(rows) - answerable_count} unanswerable.")
    print(f"Unique corpus passages: {len(corpus)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
