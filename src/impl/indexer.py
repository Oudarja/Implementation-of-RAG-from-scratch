# import os
# from typing import List
# from src.interface.base_datastore import DataItem
# from src.interface.base_indexer import BaseIndexer
# from pdf2image import convert_from_path
# import pytesseract


# class Indexer(BaseIndexer):
#     def __init__(self):
#         """
#         OCR-based Indexer for PDFs.
#         This Indexer converts each PDF page to an image, extracts text via Tesseract,
#         splits the text into chunks, and prepares DataItem objects for embedding.
#         """
#         # Optional: adjust chunk size to match your embedding model limits
#         self.chunk_size = 1000  

#     def index(self, document_paths: List[str]) -> List[DataItem]:
#         """
#         Process a list of PDF file paths and return a list of DataItem objects.

#         Steps:
#         1. Convert PDF pages to images using pdf2image.
#         2. Extract text from each page using pytesseract (OCR).
#         3. Combine page texts into a full document string.
#         4. Split text into manageable chunks.
#         5. Create DataItem objects with content and source reference.
#         """
#         items = []

#         for doc_path in document_paths:
#             # Step 1: Convert PDF pages to images
#             pages = convert_from_path(doc_path)

#             # Step 2: Extract text from each page
#             page_texts = [pytesseract.image_to_string(page) for page in pages]

#             # Step 3: Combine into full document text
#             full_text = "\n".join(page_texts)

#             # Step 4: Split text into chunks
#             chunks = [
#                 full_text[i:i + self.chunk_size]
#                 for i in range(0, len(full_text), self.chunk_size)
#             ]

#             # Step 5: Create DataItem objects for each chunk
#             for i, chunk in enumerate(chunks):
#                 source = f"{os.path.basename(doc_path)}:{i}"
#                 item = DataItem(content=chunk, source=source)
#                 items.append(item)

#         return items

import os
from typing import List
from src.interface.base_datastore import DataItem
from src.interface.base_indexer import BaseIndexer
from pdf2image import convert_from_path
import pytesseract


class Indexer(BaseIndexer):
    def __init__(self, chunk_size: int = 1000):
        """
        OCR-based Indexer for PDFs.

        This Indexer:
        1. Converts each PDF page to an image using pdf2image.
        2. Extracts text from images via Tesseract OCR.
        3. Splits the text into manageable chunks.
        4. Creates DataItem objects ready for embedding.
        
        Args:
            chunk_size (int): Number of characters per chunk.
        """
        self.chunk_size = chunk_size

    def index(self, document_paths: List[str]) -> List[DataItem]:
        """
        Process a list of PDF files into DataItem chunks for RAG embedding.

        Args:
            document_paths (List[str]): List of paths to PDF documents.

        Returns:
            List[DataItem]: List of DataItem objects containing chunked text and source info.
        """
        items = []

        for doc_path in document_paths:
            if not os.path.exists(doc_path):
                print(f"Warning: File not found: {doc_path}")
                continue

            try:
                # Step 1: Convert PDF pages to images
                pages = convert_from_path(doc_path)

                # Step 2: Extract text from each page
                page_texts = [pytesseract.image_to_string(page) for page in pages]

                # Step 3: Combine all page texts
                full_text = "\n".join(page_texts)

                # Step 4: Split text into chunks
                chunks = [
                    full_text[i:i + self.chunk_size]
                    for i in range(0, len(full_text), self.chunk_size)
                ]

                # Step 5: Create DataItem objects
                for i, chunk in enumerate(chunks):
                    source = f"{os.path.basename(doc_path)}:{i}"
                    items.append(DataItem(content=chunk, source=source))

            except Exception as e:
                print(f"Error processing {doc_path}: {e}")

        return items
