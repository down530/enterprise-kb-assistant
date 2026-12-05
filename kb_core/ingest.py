"""Markdown corpus loader with stable source metadata."""
import hashlib
import json
from pathlib import Path


def load_corpus_sources(data_dir: Path) -> tuple[dict, list[tuple[Path, dict]]]:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {
        path.relative_to(data_dir).as_posix(): path
        for path in data_dir.rglob("*.md")
    }
    provenance = {
        item["file"]: item
        for item in manifest["documents"]
    }
    if set(provenance) != set(files):
        raise ValueError("Corpus Markdown files do not match manifest.json")
    return manifest, [
        (files[source_path], provenance[source_path])
        for source_path in sorted(files)
    ]


def parse_document(
    file_path: Path, source_path: str | None = None
) -> tuple[str, dict[str, str]]:
    if file_path.suffix.lower() != ".md":
        raise ValueError(f"仅支持 Markdown 语料文件: {file_path.name}")

    source_path = source_path or file_path.name
    text = file_path.read_text(encoding="utf-8")
    metadata = {
        "source_id": hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16],
        "filename": file_path.name,
        "source_path": source_path,
    }
    return text, metadata
