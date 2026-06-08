from pathlib import Path
import re

from docx import Document


target = Path.home() / "Desktop" / "基于NB-IoT的智能停车管理系统的设计与实现 初稿 - 副本_第二章与算法引用增强版.docx"
out = Path(__file__).resolve().parents[1] / "tail_citations_dump.txt"
doc = Document(str(target))

patterns = [
    re.compile(r"。\s*\[[0-9,\-\s]+\]\s*$"),
    re.compile(r"。\s*（\s*\[[0-9,\-\s]+\]\s*）\s*$"),
]

lines = []
for i, paragraph in enumerate(doc.paragraphs):
    text = paragraph.text.strip()
    if any(pattern.search(text) for pattern in patterns):
        lines.append(f"--- {i}\n{text}\n")

out.write_text("\n".join(lines), encoding="utf-8")
print(out)
