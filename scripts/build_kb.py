"""
一键构建知识库脚本
扫描 data/synthetic/ 目录，解析所有文档、计算向量并索引到 ChromaDB

Usage:
    python scripts/build_kb.py              # 增量构建
    python scripts/build_kb.py --force       # 强制重建
    python scripts/build_kb.py --data-dir ./my_docs  # 指定目录
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from kb_core.ingest import parse_document
from kb_core.chunking import chunk_document
from kb_core.embedding import LocalEmbeddingModel
from kb_core.vector_store import VectorStoreManager

EMBEDDING_BATCH_SIZE = 32


def build_knowledge_base(data_dir: str = None, force_rebuild: bool = False):
    if data_dir is None:
        data_dir = project_root / "data" / "synthetic"
    else:
        data_dir = Path(data_dir)

    if not data_dir.exists():
        print(f"[ERROR] 目录不存在: {data_dir}")
        print("请先运行: python scripts/seed_real_data.py")
        sys.exit(1)

    files = sorted(path for path in data_dir.iterdir() if path.is_file())
    if not files:
        print(f"[ERROR] 目录中没有文件: {data_dir}")
        sys.exit(1)

    # 强制重建
    if force_rebuild:
        import shutil
        chroma_dir = project_root / "chroma_db"
        if chroma_dir.exists():
            shutil.rmtree(chroma_dir)
            print(f"[INFO] 已清除旧的向量库: {chroma_dir}")

    # 初始化
    store = VectorStoreManager()
    print(f"[INFO] 向量库: {store.persist_directory}")
    print(f"[INFO] Embedding 模型加载中...")
    embed_model = LocalEmbeddingModel()

    for f in files:
        try:
            # 1. 解析
            text, metadata = parse_document(f)

            # 2. 切分
            chunks = chunk_document(text, metadata)

            # 3. 分批向量化并存储，避免一次保留整篇文档的向量矩阵
            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
                embeddings = embed_model.encode(
                    [chunk.page_content for chunk in batch]
                ).tolist()
                store.add_documents(batch, embeddings, chunk_offset=start)

            print(f"  [OK] {f.name} -> {len(chunks)} 个片段")
        except Exception as e:
            print(f"  [FAIL] {f.name}: {e}")

    # 打印统计
    stats = store.get_stats()
    print(f"\n{'=' * 50}")
    print(f"知识库构建完成!")
    print(f"  文档数: {stats['total_documents']}")
    print(f"  总片段数: {stats['total_chunks']}")
    print(f"{'=' * 50}")
    print("\n下一步: python -m api.run_api")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="构建企业知识库")
    parser.add_argument("--data-dir", help="文档目录路径")
    parser.add_argument("--force", action="store_true", help="强制重建")
    args = parser.parse_args()

    build_knowledge_base(data_dir=args.data_dir, force_rebuild=args.force)
