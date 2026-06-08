from pathlib import Path

from docx import Document


docx = Path(r"C:\Users\LaViedroMadesy\Desktop\基于NB-IoT的智能停车管理系统的设计与实现  - 副本 (2).docx")
out = Path(__file__).resolve().parents[1] / "thesis_paragraphs.txt"
doc = Document(str(docx))

lines = []
for i, paragraph in enumerate(doc.paragraphs):
    text = paragraph.text.strip()
    if text:
        lines.append(f"{i:04d}\t{text}")

out.write_text("\n".join(lines), encoding="utf-8")
print(out)
print("paragraphs", len(doc.paragraphs))
