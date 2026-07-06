"""
RAG Retrieval + Generation Pipeline
Implements hybrid search, MMR, and streaming generation
"""
import os
import time
import logging
from typing import List, Dict, Any, Optional, AsyncGenerator
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    latency_ms: int


class RAGPipeline:
    """Production RAG pipeline with streaming support"""
    
    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        persist_dir: str = "./chroma_db",
        collection: str = "domain-qa",
        top_k: int = 5,
        similarity_threshold: float = 0.7,
        temperature: float = 0.1,
    ):
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name=collection,
        )
        
        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=temperature,
            streaming=True,
        )
        
        # Build prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a domain expert assistant. Answer questions using ONLY the provided context.

Guidelines:
- Be concise and accurate
- Cite sources using [source_name] format
- If context doesn't contain the answer, say "I don't have enough information to answer this question"
- Don't hallucinate or make up information
- Use a professional, helpful tone"""),
            ("human", """Context:
{context}

Question: {question}

Answer:"""),
        ])
        
        # Build retrieval chain
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": top_k,
                "fetch_k": top_k * 3,
                "lambda_mult": 0.5,
            }
        )
        
        self.chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    @classmethod
    def from_config(cls, config_path: str) -> "RAGPipeline":
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        return cls(
            embedding_model=config["model"]["embedding"],
            llm_model=config["model"]["llm"],
            persist_dir=config["vector_store"]["persist_dir"],
            collection=config["vector_store"]["collection"],
            top_k=config["rag"]["top_k"],
            similarity_threshold=config["rag"]["similarity_threshold"],
        )
    
    def _format_docs(self, docs: List[Document]) -> str:
        """Format documents for context"""
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", f"doc_{i}")
            formatted.append(f"[{source}]\n{doc.page_content}")
        return "\n\n".join(formatted)
    
    def _get_sources(self, docs: List[Document]) -> List[Dict[str, Any]]:
        """Extract source information"""
        sources = []
        for doc in docs:
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "content_preview": doc.page_content[:200] + "...",
                "metadata": {k: v for k, v in doc.metadata.items() if k != "doc_hash"},
            })
        return sources
    
    async def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Execute RAG query and return complete response"""
        start_time = time.time()
        
        # Retrieve relevant docs
        k = top_k or self.top_k
        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 3, "lambda_mult": 0.5},
        )
        
        if filter_metadata:
            retriever.search_kwargs["filter"] = filter_metadata
        
        docs = await retriever.ainvoke(question)
        
        # Filter by similarity threshold
        docs_with_scores = await self.vectorstore.asimilarity_search_with_score(
            question, k=k
        )
        filtered_docs = [
            doc for doc, score in docs_with_scores 
            if (1 - score) >= self.similarity_threshold
        ]
        
        if not filtered_docs:
            return RAGResult(
                answer="I don't have enough information to answer this question.",
                sources=[],
                confidence=0.0,
                latency_ms=int((time.time() - start_time) * 1000),
            ).__dict__
        
        # Generate answer
        context = self._format_docs(filtered_docs)
        answer = await self.chain.ainvoke({"context": context, "question": question})
        
        # Calculate confidence based on retrieval scores
        scores = [1 - score for _, score in docs_with_scores[:len(filtered_docs)]]
        confidence = sum(scores) / len(scores) if scores else 0.0
        
        latency_ms = int((time.time() - start_time) * 1000)
        
        return RAGResult(
            answer=answer,
            sources=self._get_sources(filtered_docs),
            confidence=confidence,
            latency_ms=latency_ms,
        ).__dict__
    
    async def stream_query(
        self,
        question: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens"""
        start_time = time.time()
        
        k = top_k or self.top_k
        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 3, "lambda_mult": 0.5},
        )
        
        if filter_metadata:
            retriever.search_kwargs["filter"] = filter_metadata
        
        docs = await retriever.ainvoke(question)
        
        docs_with_scores = await self.vectorstore.asimilarity_search_with_score(
            question, k=k
        )
        filtered_docs = [
            doc for doc, score in docs_with_scores 
            if (1 - score) >= self.similarity_threshold
        ]
        
        if not filtered_docs:
            yield "I don't have enough information to answer this question."
            return
        
        context = self._format_docs(filtered_docs)
        
        # Stream tokens
        async for chunk in self.llm.astream(
            self.prompt.format_messages(context=context, question=question)
        ):
            if chunk.content:
                yield chunk.content
        
        latency_ms = int((time.time() - start_time) * 1000)
        logger.info(f"Query completed in {latency_ms}ms")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        try:
            collection = self.vectorstore._collection
            count = collection.count()
            return {
                "collection": self.vectorstore._collection.name,
                "document_count": count,
                "embedding_model": self.embeddings.model,
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}