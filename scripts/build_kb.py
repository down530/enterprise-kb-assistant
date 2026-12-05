"""Build the source-verified Markdown corpus into ChromaDB."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CHUNK_SIZE
from kb_core.chunking import chunk_document
from kb_core.embedding import LocalEmbeddingModel
from kb_core.ingest import load_corpus_sources, parse_document
from kb_core.vector_store import VectorStoreManager

EMBEDDING_BATCH_SIZE = 32


def build_knowledge_base(data_dir: Path, force_rebuild: bool = False) -> int:
    if not any(data_dir.rglob("*.md")):
        raise FileNotFoundError(f"No Markdown corpus found in {data_dir}")

    manifest, sources = load_corpus_sources(data_dir)

    store = VectorStoreManager()
    if force_rebuild:
        store.reset_collection()
    embedding_model = LocalEmbeddingModel()

    for path, provenance in sources:
        source_path = path.relative_to(data_dir).as_posix()
        text, metadata = parse_document(path, source_path)
        metadata.update(
            {
                key: value
                for key, value in provenance.items()
                if key != "file"
            }
        )
        metadata["retrieved_on"] = provenance.get(
            "retrieved_on", manifest["retrieved_on"]
        )
        chunks = chunk_document(text, metadata)
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
            embeddings = embedding_model.encode(
                [chunk.page_content for chunk in batch]
            ).tolist()
            store.add_documents(batch, embeddings, chunk_offset=start)
        print(f"{source_path}: {len(chunks)} chunks")

    total = store.get_stats()["total_chunks"]
    print(f"Built {total} chunks from {len(sources)} corpus documents.")
    print(
        f"Chunking: {CHUNK_SIZE} characters, "
        f"{EMBEDDING_BATCH_SIZE} embedding inputs per batch."
    )
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the study corpus.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "corpus",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the study collection before indexing.",
    )
    args = parser.parse_args()
    build_knowledge_base(args.data_dir, args.force)
