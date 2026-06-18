"""
Document Loader — Phase 1
WHY: Before we can chunk, we need to load documents into memory.
We support multiple formats because real-world data is messy.
"""

import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document


class DocumentLoader:
    """
    Loads documents from disk into LangChain Document objects.
    LangChain's Document has two fields:
      - page_content: the actual text
      - metadata: dict with source, page number, etc.
    """

    def load_text(self, file_path: str) -> List[Document]:
        """Load a plain text file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found:{file_path}")

        text = path.read_text(encoding="utf-8")

        # WHY metadata? We store the source so we can cite it later.
        # This is critical for production — users want to know WHERE
        # the answer came from.
        return [Document(
            page_content=text,
            metadata={"source": str(path), "type": "text"}
        )]

    def load_pdf(self, file_path: str) -> List[Document]:
        """
        Load a PDF file. Returns one Document per page.
        WHY per page? Gives us free granularity and better metadata.
        """
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Enrich metadata with the source file name
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["type"] = "pdf"

        return documents

    def load_directory(self, dir_path: str) -> List[Document]:
        """
        Load all supported files from a directory.
        WHY: In production, you'll ingest entire folders of docs.
        """
        documents = []
        dir_path = Path(dir_path)

        for file_path in dir_path.rglob("*"):
            if file_path.suffix == ".txt":
                documents.extend(self.load_text(str(file_path)))
            elif file_path.suffix == ".pdf":
                documents.extend(self.load_pdf(str(file_path)))
            # Add more formats here as needed

        print(f"Loaded{len(documents)} document(s) from{dir_path}")
        return documents