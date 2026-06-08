"""Document chunking for RAG pipeline."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from hospital_triage.config import settings


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    Preserves source metadata on every chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(documents)
    return chunks


def chunk_text(text: str, source: str = "unknown") -> list[Document]:
    """Convenience wrapper: chunk a raw string and tag it with a source."""
    doc = Document(page_content=text, metadata={"source": source})
    return chunk_documents([doc])
