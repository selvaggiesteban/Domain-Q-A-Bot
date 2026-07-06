"""
LLM-as-Judge Evaluation (DoorDash Simulation Pattern)
Evaluates RAG system using GPT-4o-mini as judge
"""
import os
import json
import asyncio
import logging
import argparse
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from tqdm.asyncio import tqdm_asyncio

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    question: str
    answer: str
    faithfulness: float  # 0-1: answer grounded in context
    relevance: float     # 0-1: answer addresses question
    hallucination: bool  # True if hallucinated
    hallucination_details: str
    latency_ms: int
    timestamp: str


class LLMEvaluator:
    """LLM-as-judge evaluator for RAG systems"""
    
    FAITHFULNESS_PROMPT = """You are an expert evaluator. Assess if the ANSWER is faithful to the CONTEXT.

CONTEXT:
{context}

QUESTION: {question}
ANSWER: {answer}

Rate FAITHFULNESS (0.0 to 1.0):
- 1.0: Answer is fully supported by context
- 0.5: Answer partially supported, some claims unverified
- 0.0: Answer contradicts context or makes unsupported claims

Return JSON: {{"score": 0.0, "reasoning": "..."}}"""

    RELEVANCE_PROMPT = """You are an expert evaluator. Assess if the ANSWER addresses the QUESTION.

QUESTION: {question}
ANSWER: {answer}

Rate RELEVANCE (0.0 to 1.0):
- 1.0: Directly and completely answers the question
- 0.5: Partially answers or addresses related topic
- 0.0: Does not answer the question

Return JSON: {{"score": 0.0, "reasoning": "..."}}"""

    HALLUCINATION_PROMPT = """You are an expert evaluator. Detect if the ANSWER contains hallucinations (claims not in CONTEXT).

CONTEXT:
{context}

QUESTION: {question}
ANSWER: {answer}

Return JSON: {{"hallucinated": true/false, "details": "specific hallucinated claims or 'none'"}}"""

    def __init__(self, judge_model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.llm = ChatOpenAI(model=judge_model, temperature=temperature)
        
        self.faithfulness_chain = (
            ChatPromptTemplate.from_template(self.FAITHFULNESS_PROMPT)
            | self.llm
            | JsonOutputParser()
        )
        
        self.relevance_chain = (
            ChatPromptTemplate.from_template(self.RELEVANCE_PROMPT)
            | self.llm
            | JsonOutputParser()
        )
        
        self.hallucination_chain = (
            ChatPromptTemplate.from_template(self.HALLUCINATION_PROMPT)
            | self.llm
            | JsonOutputParser()
        )
    
    async def evaluate(
        self, 
        question: str, 
        answer: str, 
        context: str
    ) -> EvalResult:
        """Run all evaluation metrics"""
        
        # Run evaluations in parallel
        faithfulness_task = self.faithfulness_chain.ainvoke({
            "context": context, "question": question, "answer": answer
        })
        relevance_task = self.relevance_chain.ainvoke({
            "question": question, "answer": answer
        })
        hallucination_task = self.hallucination_chain.ainvoke({
            "context": context, "question": question, "answer": answer
        })
        
        faithfulness_result, relevance_result, hallucination_result = await asyncio.gather(
            faithfulness_task, relevance_task, hallucination_task
        )
        
        return EvalResult(
            question=question,
            answer=answer,
            faithfulness=faithfulness_result["score"],
            relevance=relevance_result["score"],
            hallucination=hallucination_result["hallucinated"],
            hallucination_details=hallucination_result["details"],
            latency_ms=0,  # Will be set by caller
            timestamp=datetime.utcnow().isoformat(),
        )


async def run_evaluation(
    test_file: str,
    rag_pipeline,
    evaluator: LLMEvaluator,
    output_file: str,
    max_concurrent: int = 5,
) -> List[EvalResult]:
    """Run evaluation on test set"""
    
    # Load test cases
    with open(test_file) as f:
        test_cases = [json.loads(line) for line in f]
    
    logger.info(f"Loaded {len(test_cases)} test cases")
    
    # Semaphore for concurrency control
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def evaluate_one(case: Dict) -> EvalResult:
        async with semaphore:
            import time
            start = time.time()
            
            # Get RAG response
            result = await rag_pipeline.query(
                question=case["question"],
                top_k=case.get("top_k", 5),
            )
            
            latency_ms = int((time.time() - start) * 1000)
            
            # Get context for evaluation
            docs = await rag_pipeline.vectorstore.asimilarity_search(
                case["question"], k=5
            )
            context = "\n\n".join([d.page_content for d in docs])
            
            # Evaluate
            eval_result = await evaluator.evaluate(
                question=case["question"],
                answer=result["answer"],
                context=context,
            )
            eval_result.latency_ms = latency_ms
            
            return eval_result
    
    # Run evaluations
    tasks = [evaluate_one(case) for case in test_cases]
    results = await tqdm_asyncio.gather(*tasks, desc="Evaluating")
    
    # Save results
    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")
    
    # Print summary
    print_summary(results)
    
    return results


def print_summary(results: List[EvalResult]):
    """Print evaluation summary"""
    n = len(results)
    faithfulness = sum(r.faithfulness for r in results) / n
    relevance = sum(r.relevance for r in results) / n
    hallucination_rate = sum(1 for r in results if r.hallucination) / n
    avg_latency = sum(r.latency_ms for r in results) / n
    
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Total Cases: {n}")
    print(f"Faithfulness: {faithfulness:.3f}")
    print(f"Relevance: {relevance:.3f}")
    print(f"Hallucination Rate: {hallucination_rate:.1%}")
    print(f"Avg Latency: {avg_latency:.0f}ms")
    print("="*50)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True, help="Test cases JSONL")
    parser.add_argument("--output", default="eval_results.jsonl", help="Output file")
    parser.add_argument("--judge-model", default="gpt-4o-mini", help="Judge model")
    parser.add_argument("--max-concurrent", type=int, default=5)
    args = parser.parse_args()
    
    # Initialize (would import actual pipeline)
    # rag_pipeline = RAGPipeline.from_config("config.yaml")
    # evaluator = LLMEvaluator(judge_model=args.judge_model)
    # await run_evaluation(args.test_file, rag_pipeline, evaluator, args.output, args.max_concurrent)
    
    print("Evaluation module ready. Import and use in your test script.")


if __name__ == "__main__":
    asyncio.run(main())