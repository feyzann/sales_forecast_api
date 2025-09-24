from pdfminer.high_level import extract_text
from pathlib import Path
pdf_path = Path(r"Otomatik Satış ve Stok Tahminleme API'si - Kapsamlı Teknik Rehber.pdf")
out_path = Path("pdf_extracted.txt")
text = extract_text(str(pdf_path))
out_path.write_text(text, encoding="utf-8")
print("EXTRACT_OK:", out_path)
