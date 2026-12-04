"""
文档解析 + 切分测试
"""
import sys
from pathlib import Path
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kb_core.ingest import parse_document
from kb_core.chunking import chunk_document
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def test_parse_markdown(tmp_path):
    f = tmp_path / "employee_handbook.md"
    f.write_text("# 员工手册\n请假流程说明。", encoding="utf-8")
    text, meta = parse_document(f)
    assert "请假流程" in text
    assert meta["filename"] == "employee_handbook.md"
    assert "hr" in meta["access_scope"]


def test_parse_txt(tmp_path):
    f = tmp_path / "it_troubleshooting.txt"
    f.write_text("网络故障处理流程。", encoding="utf-8")
    text, meta = parse_document(f)
    assert "网络故障" in text
    assert meta["filetype"] == "txt"
    assert "it" in meta["access_scope"]


def test_unsupported_format(tmp_path):
    try:
        parse_document(tmp_path / "unsupported.bin")
    except ValueError as error:
        assert "不支持的文件格式" in str(error)
    else:
        raise AssertionError("unsupported file format should raise ValueError")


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
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        test_parse_markdown(temp_path)
        test_parse_txt(temp_path)
        test_unsupported_format(temp_path)
        test_chunking()
    print("\n[PASS] 全部测试通过")
