# -*- coding: utf-8 -*-
"""
md2docx.py —— 把本项目 文档/ 下的 Markdown 转成风格一致的 docx

项目约定每份文档都有 .md 与 .docx 两版，内容一致。本机没有 pandoc，
所以用 python-docx 自己转，只处理本项目文档用到的语法子集：
    标题 # ## ###、表格、有序/无序列表、代码块、引用、粗体、段落

用法：
    python tools/md2docx.py 手写识别训练集\\文档\\06_实验口径修正记录.md
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def set_font(doc: Document) -> None:
    """中文字体：正文用宋体，标题用黑体。"""
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def add_inline(par, text: str) -> None:
    """处理 **粗体** 和 `代码`，其余按普通文本。"""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = par.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        else:
            par.add_run(tok)


def split_row(line: str) -> list:
    """把 | a | b | c | 拆成 ['a','b','c']。"""
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    md = src.read_text(encoding="utf-8").splitlines()

    doc = Document()
    set_font(doc)

    i = 0
    n = len(md)
    while i < n:
        line = md[i]
        stripped = line.strip()

        # 代码块
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not md[i].strip().startswith("```"):
                buf.append(md[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            run = p.add_run("\n".join(buf))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            continue

        # 表格：当前行以 | 开头，且下一行是分隔线
        if stripped.startswith("|") and i + 1 < n and re.match(
                r"^\|[\s:\-|]+\|$", md[i + 1].strip()):
            header = split_row(stripped)
            i += 2
            rows = []
            while i < n and md[i].strip().startswith("|"):
                rows.append(split_row(md[i].strip()))
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, h in enumerate(header):
                cell = table.rows[0].cells[j]
                cell.text = ""
                par = cell.paragraphs[0]
                add_inline(par, h)
                for r in par.runs:
                    r.bold = True
            for row in rows:
                cells = table.add_row().cells
                for j, val in enumerate(row[:len(header)]):
                    cells[j].text = ""
                    add_inline(cells[j].paragraphs[0], val)
            doc.add_paragraph()
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            h = doc.add_heading(level=min(level, 4))
            run = h.add_run(m.group(2))
            run.font.name = "黑体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
            i += 1
            continue

        # 分隔线
        if re.match(r"^-{3,}$", stripped):
            i += 1
            continue

        # 引用
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            add_inline(p, stripped.lstrip("> ").strip())
            for r in p.runs:
                r.italic = True
            i += 1
            continue

        # 列表
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            indent = len(m.group(1))
            style = "List Number" if re.match(r"\d+\.", m.group(2)) else "List Bullet"
            p = doc.add_paragraph(style=style)
            if indent >= 2:
                p.paragraph_format.left_indent = Pt(24 + indent * 6)
            add_inline(p, m.group(3))
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        if stripped.startswith("|") or stripped.startswith("```"):
            add_inline(p, stripped)
        else:
            add_inline(p, stripped)
        i += 1

    out = src.with_suffix(".docx")
    doc.save(out)
    print(f"已生成 {out}  ({out.stat().st_size/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())