"""Markdown corpus ingestion and chunking tests."""
from config.settings import CHUNK_SIZE
from kb_core.chunking import chunk_document
from kb_core.ingest import parse_document


def test_parse_markdown_adds_stable_source_metadata(tmp_path):
    source = tmp_path / "policy.md"
    source.write_text("# 年休假\n连续工作满12个月。", encoding="utf-8")

    text, metadata = parse_document(source)

    assert "连续工作满12个月" in text
    assert metadata["filename"] == "policy.md"
    assert len(metadata["source_id"]) == 16


def test_parse_rejects_non_markdown(tmp_path):
    source = tmp_path / "policy.txt"
    source.write_text("制度", encoding="utf-8")

    try:
        parse_document(source)
    except ValueError as error:
        assert "仅支持 Markdown" in str(error)
    else:
        raise AssertionError("non-Markdown corpus should be rejected")


def test_chunking_preserves_source_metadata():
    text = "年休假相关制度。" * 200
    metadata = {"source_id": "test_source", "filename": "policy.md"}

    chunks = chunk_document(text, metadata)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)
    assert all(chunk.metadata["source_id"] == "test_source" for chunk in chunks)
