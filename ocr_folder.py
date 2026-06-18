from pathlib import Path
import fitz
import pytesseract
from PIL import Image
import io

# ==================================
# НАСТРОЙКИ
# ==================================

PDF_FOLDER = Path(r"D:\PDF")

SOURCE_FILE = Path("source.txt")

TESSERACT_PATH = r"C:\Users\a.kuznecov\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# ==================================

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

print(f"Найдено PDF: {len(pdf_files)}")

with open(SOURCE_FILE, "a", encoding="utf-8") as out:

    for pdf_file in pdf_files:

        print(f"\nОбработка: {pdf_file.name}")

        out.write("\n\n")
        out.write("=" * 80)
        out.write("\n")
        out.write(f"ФАЙЛ: {pdf_file.name}\n")
        out.write("=" * 80)
        out.write("\n\n")

        doc = fitz.open(pdf_file)

        for page_num in range(len(doc)):

            page = doc[page_num]

            pix = page.get_pixmap(
                matrix=fitz.Matrix(3, 3)
            )

            img = Image.open(
                io.BytesIO(
                    pix.tobytes("png")
                )
            )

            text = pytesseract.image_to_string(
                img,
                lang="rus+eng"
            )

            out.write(text)
            out.write("\n\n")

        doc.close()

print("\nГотово.")