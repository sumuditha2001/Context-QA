from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

import os
import shutil

VECTOR_DB_PATH = "vector_store"
SOURCE_DIR = "data"


def run():
    build_vector_store()


def build_vector_store():
    raw_docs = fetch_documents()
    doc_chunks = split_into_chunks(raw_docs)
    save_to_chroma(doc_chunks)


def fetch_documents():
    dir_loader = DirectoryLoader(SOURCE_DIR, glob="*.md")
    docs = dir_loader.load()
    return docs


def split_into_chunks(docs: list[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(docs)
    print(f"Split {len(docs)} documents into {len(chunks)} chunks.")

    sample_chunk = chunks[10]
    print(sample_chunk.page_content)
    print(sample_chunk.metadata)

    return chunks


def save_to_chroma(chunks: list[Document]):
    # Remove existing vector store
    if os.path.exists(VECTOR_DB_PATH):
        shutil.rmtree(VECTOR_DB_PATH)

    # Create and persist new vector DB
    vector_db = Chroma.from_documents(
        chunks,
        OpenAIEmbeddings(),
        persist_directory=VECTOR_DB_PATH
    )
    vector_db.persist()

    print(f"Stored {len(chunks)} chunks in {VECTOR_DB_PATH}.")


if __name__ == "__main__":
    run()
