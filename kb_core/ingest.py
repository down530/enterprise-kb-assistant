"""Markdown corpus loader with stable source metadata."""
import hashlib
from pathlib import Path


def parse_document(file_path: Path) -> tuple[str, dict[str, str]]:
    if file_path.suffix.lower() != ".md":
        raise ValueError(f"仅支持 Markdown 语料文件: {file_path.name}")

    text = file_path.read_text(encoding="utf-8")
    metadata = {
        "source_id": hashlib.sha256(file_path.name.encode("utf-8")).hexdigest()[:16],
        "filename": file_path.name,
    }
    return text, metadata
