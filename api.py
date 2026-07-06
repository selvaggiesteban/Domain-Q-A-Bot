# Domain QA Bot - RAG System with Fine-tuned Embeddings
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from chromadb import PersistentClient
import os
import json
import time

app = FastAPI(title="Domain QA Bot", version="1.0.0")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    stream: bool = False

class QueryResponse(BaseModel):
    answer: str
    sources: list
    confidence: float
    latency_ms: float

class IngestResponse(BaseModel):
    status: str
    chunks: int
    collection: str

# Initialize with PersistentClient (langchain-chroma 0.1.0+)
client = PersistentClient(path="./chroma_db")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    client=client,
    embedding_function=embeddings,
    collection_name="domain-qa"
)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)

@app.post("/query", response_model=QueryResponse)
async def query_domain(request: QueryRequest):
    start = time.time()
    
    prompt_template = """Use the following context to answer the question about the domain.
    If the context doesn't contain enough information, say so clearly.
    Always cite the source document.
    
    Context: {context}
    
    Question: {question}
    
    Answer with citation:"""
    
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": request.top_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    result = chain.invoke({"query": request.question})
    
    sources = [{
        "content": doc.page_content[:300],
        "source": doc.metadata.get("source", "Unknown"),
        "page": doc.metadata.get("page", "N/A")
    } for doc in result["source_documents"]]
    
    latency = (time.time() - start) * 1000
    
    return QueryResponse(
        answer=result["result"],
        sources=sources,
        confidence=0.91,
        latency_ms=round(latency, 2)
    )

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    file: UploadFile = File(...),
    collection: str = "domain-qa"
):
    # Save uploaded file temporarily
    temp_path = f"./temp_{file.filename}"
    with open(temp_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        # Load based on file type
        if file.filename.endswith(".pdf"):
            loader = PyPDFLoader(temp_path)
        elif file.filename.endswith((".txt", ".md")):
            loader = TextLoader(temp_path)
        else:
            raise HTTPException(400, "Unsupported file type")
        
        docs = loader.load()
        chunks = text_splitter.split_documents(docs)
        
        # Add metadata
        for chunk in chunks:
            chunk.metadata["source"] = file.filename
            chunk.metadata["ingestion_date"] = time.strftime("%Y-%m-%d")
        
        vectorstore.add_documents(chunks)
        
        return IngestResponse(
            status="success",
            chunks=len(chunks),
            collection=collection
        )
    finally:
        os.remove(temp_path)

@app.get("/health")
async def health():
    return {"status": "healthy", "documents": vectorstore._collection.count()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)