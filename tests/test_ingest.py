"""Markdown corpus ingestion and chunking tests."""
from config.settings import CHUNK_SIZE
from kb_core.chunking import chunk_document
from kb_core.ingest import load_corpus_sources, parse_document


def test_parse_markdown_adds_stable_source_metadata(tmp_path):
    source = tmp_path / "policy.md"
    source.write_text("# 年休假\n连续工作满12个月。", encoding="utf-8")

    text, metadata = parse_document(source)

    assert "连续工作满12个月" in text
    assert metadata["filename"] == "policy.md"
    assert metadata["source_path"] == "policy.md"
    assert len(metadata["source_id"]) == 16


def test_nested_corpus_sources_use_relative_paths(tmp_path):
    source_dir = tmp_path / "enterprise_hr"
    source_dir.mkdir()
    source = source_dir / "policy.md"
    source.write_text("# 员工手册", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        '{"documents":[{"file":"enterprise_hr/policy.md"}]}',
        encoding="utf-8",
    )

    _, sources = load_corpus_sources(tmp_path)
    text, metadata = parse_document(
        sources[0][0], sources[0][0].relative_to(tmp_path).as_posix()
    )

    assert "员工手册" in text
    assert metadata["source_path"] == "enterprise_hr/policy.md"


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
