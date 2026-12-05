"""Load and validate the JSONL retrieval corpus."""
import json
from pathlib import Path


def load_jsonl_corpus(path: Path) -> list[dict]:
    documents = []
    seen_ids = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
        missing = {"doc_id", "title", "text"} - item.keys()
        if missing:
            raise ValueError(
                f"{path.name}:{line_number}: missing fields {sorted(missing)}"
            )
        if not item["doc_id"] or not item["text"]:
            raise ValueError(f"{path.name}:{line_number}: doc_id and text are required")
        if item["doc_id"] in seen_ids:
            raise ValueError(f"{path.name}:{line_number}: duplicate doc_id")
        seen_ids.add(item["doc_id"])
        documents.append(item)
    if not documents:
        raise ValueError(f"Corpus is empty: {path}")
    return documents
