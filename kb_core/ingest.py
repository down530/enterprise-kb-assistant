"""
多格式文档解析器
支持: .docx, .pdf, .md, .txt, .pptx
"""
import hashlib
from pathlib import Path
from typing import Tuple, Dict


def compute_source_id(filename: str) -> str:
    """根据文件名生成唯一 source_id"""
    return hashlib.md5(filename.encode()).hexdigest()


def parse_docx(file_path: Path) -> str:
    """解析 Word 文档，提取纯文本"""
    import docx
    doc = docx.Document(str(file_path))
    paragraphs = []
    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text)
    # 也提取表格内容
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text for cell in row.cells)
            if row_text.strip():
                paragraphs.append(row_text)
    return "\n".join(paragraphs)


def parse_pdf(file_path: Path) -> str:
    """解析 PDF 文档，逐页提取文本"""
    pages = []
    # 优先使用 pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(str(file_path)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    pages.append(f"[第 {i+1} 页] {text}")
    except ImportError:
        # 备用：PyMuPDF (fitz)
        try:
            import fitz
            doc = fitz.open(str(file_path))
            for i, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    pages.append(f"[第 {i+1} 页] {text}")
            doc.close()
        except ImportError:
            # 最后手段：直接当二进制文件跳过（演示中可用 .md 代替 .pdf）
            raise RuntimeError(
                "未找到 PDF 解析库 (pdfplumber / pymupdf)。"
                "考勤制度示例已改用 .md 格式，不影响整体演示。"
            )
    return "\n".join(pages)


def parse_markdown(file_path: Path) -> str:
    """解析 Markdown 文件，直接返回原始文本（LLM 能理解 Markdown 格式）"""
    return file_path.read_text(encoding="utf-8")


def parse_txt(file_path: Path) -> str:
    """解析纯文本文件"""
    return file_path.read_text(encoding="utf-8")


def parse_pptx(file_path: Path) -> str:
    """解析 PowerPoint，提取幻灯片文本"""
    from pptx import Presentation
    slides = []
    prs = Presentation(str(file_path))
    for slide_num, slide in enumerate(prs.slides, 1):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text)
        if slide_text:
            slides.append(f"[幻灯片 {slide_num}] " + "\n".join(slide_text))
    return "\n".join(slides)


PARSERS = {
    ".docx": parse_docx,
    ".pdf": parse_pdf,
    ".md": parse_markdown,
    ".txt": parse_txt,
    ".pptx": parse_pptx,
}


def parse_document(file_path: Path) -> Tuple[str, Dict]:
    """
    解析单个文档文件，返回 (纯文本内容, 元数据字典)。

    元数据包含:
        - source_id: 文档唯一标识
        - filename: 原始文件名
        - filetype: 文件扩展名
        - access_scope: 可访问的部门列表
    """
    ext = file_path.suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"不支持的文件格式: {ext}，支持的格式: {list(PARSERS.keys())}")

    text = parser(file_path)
    filename = file_path.name

    # 从文件名推断部门标签（默认 hr）
    dept_map = {
        "employee_handbook": ["hr"],
        "attendance_policy": ["hr", "finance"],
        "reimbursement_guide": ["finance", "hr"],
        "it_troubleshooting": ["it", "engineering"],
        "it_management": ["it", "engineering"],
        "org_structure": ["engineering", "it", "hr", "finance"],
        "information_security": ["it", "engineering", "hr", "finance"],
    }
    base_name = Path(filename).stem.lower()
    access_scope = dept_map.get(base_name, ["hr"])

    metadata = {
        "source_id": compute_source_id(filename),
        "filename": filename,
        "filetype": ext.lstrip("."),
        "access_scope": access_scope,
    }

    return text, metadata
