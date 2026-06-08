from pathlib import Path

from pypdf import PdfReader


pdf = Path(r"C:\Users\LaViedroMadesy\AppData\Local\Temp\基于NB-IoT的智能停车管理系统的设计与实现_AIGC原文对照报告.pdf")
out = Path(__file__).resolve().parents[1] / "aigc_report_text.txt"

reader = PdfReader(str(pdf))
parts = []
for index, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    parts.append(f"\n===== PAGE {index} =====\n{text}")

out.write_text("\n".join(parts), encoding="utf-8")
print(out)
print("pages", len(reader.pages))
