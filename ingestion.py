# Document Ingestion Pipeline
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from chromadb import PersistentClient
import os
import argparse

def ingest_documents(data_dir: str, collection: str = "domain-qa"):
    """Ingest documents from directory into ChromaDB"""
    # Use PersistentClient for langchain-chroma 0.1.0+
    client = PersistentClient(path="./chroma_db")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        client=client,
        embedding_function=embeddings,
        collection_name=collection
    )
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    total_chunks = 0
    
    for ext, loader_cls in [(".pdf", PyPDFLoader), (".txt", TextLoader), (".md", TextLoader)]:
        try:
            loader = DirectoryLoader(
                data_dir,
                glob=f"**/*{ext}",
                loader_cls=loader_cls,
                show_progress=True
            )
            docs = loader.load()
            chunks = text_splitter.split_documents(docs)
            
            for chunk in chunks:
                chunk.metadata["source_type"] = ext[1:]
            
            vectorstore.add_documents(chunks)
            total_chunks += len(chunks)
            print(f"Ingested {len(chunks)} chunks from {ext} files")
        except Exception as e:
            print(f"Error loading {ext} files: {e}")
    
    print(f"\nTotal: {total_chunks} chunks ingested into collection '{collection}'")
    return total_chunks

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory with documents")
    parser.add_argument("--collection", default="domain-qa", help="Collection name")
    args = parser.parse_args()
    
    ingest_documents(args.data_dir, args.collection)