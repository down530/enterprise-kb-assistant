"""Build the Chinese SQuAD passage corpus into ChromaDB."""
import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document

from config.settings import CHUNK_SIZE
from kb_core.chunking import chunk_document
from kb_core.embedding import LocalEmbeddingModel
from kb_core.ingest import load_jsonl_corpus
from kb_core.vector_store import VectorStoreManager

DEFAULT_CORPUS_PATH = PROJECT_ROOT / "data" / "squad" / "knowledge_corpus.jsonl"
EMBEDDING_BATCH_SIZE = 32
DATASET_URL = "https://huggingface.co/datasets/real-jiakai/chinese-squadv2"


def build_knowledge_base(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    force_rebuild: bool = False,
) -> int:
    sources = load_jsonl_corpus(corpus_path)

    store = VectorStoreManager()
    if force_rebuild:
        store.reset_collection()
    embedding_model = LocalEmbeddingModel()

    for source in sources:
        doc_id = source["doc_id"]
        metadata = {
            "source_id": hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16],
            "source_path": doc_id,
            "filename": source["title"] or doc_id,
            "source_url": DATASET_URL,
            "source_dataset": source["source_dataset"],
            "source_revision": source["source_revision"],
            "license": source["license"],
        }
        chunks = chunk_document(source["text"], metadata)
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
            embeddings = embedding_model.encode(
                [chunk.page_content for chunk in batch]
            ).tolist()
            store.add_documents(batch, embeddings, chunk_offset=start)
    total = store.get_stats()["total_chunks"]
    print(f"Built {total} chunks from {len(sources)} corpus passages.")
    print(
        f"Chunking: {CHUNK_SIZE} characters, "
        f"{EMBEDDING_BATCH_SIZE} embedding inputs per batch."
    )
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-file",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="JSONL file containing the retrieval passages.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the SQuAD study collection before indexing.",
    )
    args = parser.parse_args()
    build_knowledge_base(args.data_file, args.force)
