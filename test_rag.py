# import lancedb

# db = lancedb.connect("data/sample-lancedb")
# table = db.open_table("rag-table")

# # Convert to pandas to inspect
# df = table.to_pandas()
# print("Total items:", len(df))
# print(df.head())
# print("Embedding dimension:", len(df.loc[0, "vector"]))
from pdf2image import convert_from_path
import pytesseract

pages = convert_from_path("sample.pdf")
texts = [pytesseract.image_to_string(page) for page in pages]
full_text = "\n".join(texts)

