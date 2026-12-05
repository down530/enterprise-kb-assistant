"""JSONL corpus ingestion and chunking tests."""
from config.settings import CHUNK_SIZE
from kb_core.chunking import chunk_document
from kb_core.ingest import load_jsonl_corpus


def test_load_jsonl_corpus_validates_and_preserves_passages(tmp_path):
    source = tmp_path / "knowledge_corpus.jsonl"
    source.write_text(
        '{"doc_id":"p1","title":"标题","text":"正文","license":"CC BY-SA 4.0"}\n',
        encoding="utf-8",
    )

    documents = load_jsonl_corpus(source)

    assert documents[0]["doc_id"] == "p1"
    assert documents[0]["text"] == "正文"


def test_load_jsonl_corpus_rejects_duplicate_ids(tmp_path):
    source = tmp_path / "knowledge_corpus.jsonl"
    row = '{"doc_id":"p1","title":"标题","text":"正文"}'
    source.write_text(f"{row}\n{row}\n", encoding="utf-8")

    try:
        load_jsonl_corpus(source)
    except ValueError as error:
        assert "duplicate doc_id" in str(error)
    else:
        raise AssertionError("duplicate document ids should be rejected")


def test_chunking_preserves_source_metadata():
    text = "阅读理解参考段落。" * 200
    metadata = {"source_id": "test_source", "filename": "passage"}

    chunks = chunk_document(text, metadata)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)
    assert all(chunk.metadata["source_id"] == "test_source" for chunk in chunks)
