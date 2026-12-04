from langchain_core.documents import Document

from kb_core.vector_store import VectorStoreManager


class FakeCollection:
    def __init__(self):
        self.calls = []

    def upsert(self, **kwargs):
        self.calls.append(kwargs)


def test_batched_document_ids_keep_original_offsets():
    store = VectorStoreManager.__new__(VectorStoreManager)
    store._collection = FakeCollection()
    document = Document(page_content="内容", metadata={"source_id": "source"})

    store.add_documents([document], [[0.1]], chunk_offset=0)
    store.add_documents([document], [[0.2]], chunk_offset=1)

    assert [call["ids"][0] for call in store._collection.calls] == [
        "source_chunk_0000",
        "source_chunk_0001",
    ]
