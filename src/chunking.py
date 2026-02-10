"""
PDF processing and text chunking module.
"""
import os
from typing import List, Dict, Tuple
from pathlib import Path
import fitz  # PyMuPDF
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


class Document:
    """Represents a text chunk with metadata."""

    def __init__(self, text: str, metadata: Dict):
        self.text = text
        self.metadata = metadata

    def __repr__(self):
        source = self.metadata.get('source', 'unknown')
        chunk_id = self.metadata.get('chunk_id', '?')
        return f"Document(source='{source}', chunk={chunk_id})"


class PDFProcessor:
    """Handles PDF loading and text extraction."""

    def __init__(self, pdf_dir: str = DATA_DIR):
        self.pdf_dir = pdf_dir

    def extract_text(self, pdf_path: str) -> List[Tuple[int, str]]:
        """Extract text from PDF using PyMuPDF."""
        pages_text = []

        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                if text.strip():
                    pages_text.append((page_num + 1, text))
            doc.close()
        except Exception as e:
            raise ValueError(f"Failed to extract text: {e}")

        return pages_text

    def load_pdf(self, pdf_path: str) -> Dict:
        """Load a single PDF."""
        filename = os.path.basename(pdf_path)
        print(f"  Loading: {filename}...")

        pages_text = self.extract_text(pdf_path)
        print(f"    ✅ {len(pages_text)} pages")

        return {
            'filename': filename,
            'path': pdf_path,
            'pages': pages_text,
            'total_pages': len(pages_text)
        }

    def load_all_pdfs(self) -> List[Dict]:
        """Load all PDFs from directory."""
        pdf_files = sorted(Path(self.pdf_dir).glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(f"No PDFs found in {self.pdf_dir}")

        print(f"\nLoading {len(pdf_files)} PDFs...")
        print("=" * 50)

        all_pdfs = []
        for pdf_path in pdf_files:
            try:
                pdf_data = self.load_pdf(str(pdf_path))
                all_pdfs.append(pdf_data)
            except Exception as e:
                print(f"  ❌ Error: {pdf_path.name}: {e}")

        print("=" * 50)
        print(f"✅ Loaded {len(all_pdfs)} PDFs")

        return all_pdfs


class TextChunker:
    """Splits text into overlapping chunks."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"✅ Chunker ready: size={chunk_size}, overlap={chunk_overlap}")

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunks.append(chunk)

            start += self.chunk_size - self.chunk_overlap

            if end >= len(text):
                break

        return chunks

    def create_documents_from_pdf(self, pdf_data: Dict) -> List[Document]:
        """Create Document objects from PDF data."""
        documents = []
        filename = pdf_data['filename']

        for page_num, page_text in pdf_data['pages']:
            chunks = self.chunk_text(page_text)

            for chunk_idx, chunk_text in enumerate(chunks):
                metadata = {
                    'source': filename,
                    'page': page_num,
                    'chunk_id': f"{filename}_p{page_num}_c{chunk_idx}"
                }

                doc = Document(text=chunk_text, metadata=metadata)
                documents.append(doc)

        return documents

    def process_all_pdfs(self, pdfs_data: List[Dict]) -> List[Document]:
        """Process all PDFs and create chunks."""
        print(f"\nChunking documents...")
        print("=" * 50)

        all_documents = []

        for pdf_data in pdfs_data:
            filename = pdf_data['filename']
            print(f"  Processing: {filename}...")

            docs = self.create_documents_from_pdf(pdf_data)
            all_documents.extend(docs)

            print(f"    ✅ {len(docs)} chunks")

        print("=" * 50)
        print(f"✅ Total chunks: {len(all_documents)}")

        return all_documents


if __name__ == "__main__":
    processor = PDFProcessor()
    pdfs = processor.load_all_pdfs()

    chunker = TextChunker()
    docs = chunker.process_all_pdfs(pdfs)

    print(f"\nSample: {docs[0]}")
    print(f"Text: {docs[0].text[:100]}...")