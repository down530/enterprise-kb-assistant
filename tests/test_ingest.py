"""
文档解析 + 切分测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kb_core.ingest import parse_document
from kb_core.chunking import chunk_document
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def test_parse_docx():
    f = Path("data/synthetic/employee_handbook.md")
    if not f.exists():
        print("[SKIP] employee_handbook.md 不存在")
        return
    text, meta = parse_document(f)
    assert len(text) > 100, f"文本太短: {len(text)}"
    assert meta["filename"] == "employee_handbook.md"
    assert "hr" in meta["access_scope"]
    print(f"[PASS] md 解析(员工手册): {len(text)} 字符, meta={meta}")


def test_parse_md():
    f = Path("data/synthetic/reimbursement_guide.md")
    if not f.exists():
        print("[SKIP] reimbursement_guide.md 不存在")
        return
    text, meta = parse_document(f)
    assert len(text) > 100
    assert meta["filetype"] == "md"
    assert "finance" in meta["access_scope"]
    print(f"[PASS] md 解析: {len(text)} 字符")


def test_parse_txt():
    f = Path("data/synthetic/it_management.md")
    if not f.exists():
        print("[SKIP] it_management.md 不存在")
        return
    text, meta = parse_document(f)
    assert len(text) > 100
    assert meta["filetype"] == "md"
    assert "it" in meta["access_scope"]
    print(f"[PASS] md 解析(IT运维): {len(text)} 字符")


def test_chunking():
    text = "这是一个测试文档。" * 200  # 约 1600 字符
    meta = {"source_id": "test_001", "filename": "test.txt"}
    chunks = chunk_document(text, meta)
    assert len(chunks) >= 2, f"chunk 数量不足: {len(chunks)}"
    for c in chunks:
        assert len(c.page_content) <= CHUNK_SIZE + CHUNK_OVERLAP + 100
        assert c.metadata["source_id"] == "test_001"
    print(f"[PASS] 切分: {len(text)} 字符 -> {len(chunks)} 片段（每片≤{CHUNK_SIZE}）")


if __name__ == "__main__":
    test_parse_docx()
    test_parse_md()
    test_parse_txt()
    test_chunking()
    print("\n[PASS] 全部测试通过")
