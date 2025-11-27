# This is for connecting all pipelione

from concurrent.futures import ThreadPoolExecutor

from dataclasses import dataclass

from typing import Dict,List,Optional

from src.interface import (
    base_datastore,
    base_evaluation,
    base_indexer,
    base_response_generator,
    base_retriever
)

'''

@dataclass is used here because RAGPipeline is 
fundamentally a structured container of components, not
a logic-heavy object.

as @dataclass is used so if a new Prevents mistakes when 
adding new components

with out @dataclass __init__ method has to be written which 
is boring 
'''

@dataclass
class RAGPipeline:
    """Main RAG pipeline that orchestrates all components."""

    data_store: base_datastore.BaseDatastore

    indexer:base_indexer.BaseIndexer

    retriever: base_retriever.BaseRetriever

    response_generator:base_response_generator.BaseResponseGenerator

    # The pipeline can work without an evaluator
    # (Without passing any evaluator)
    # In this case:
    # pipeline.evaluator becomes None.
    # This is useful when evaluation 
    # (accuracy checking, scoring, metrics) is optional.
    evaluator:Optional[base_evaluation.BaseEvaluator]=None

    def reset(self) -> None:
        """Reset the datastore."""
        self.data_store.reset()
    
    def add_documents(self,documents: List[str])->None:
        """Index a list of documents."""
        items=self.indexer.index(documents)

        self.data_store.add_items(items)
    
    def process_query(self,query:str)->str:
        search_results=self.retriever.search(query)

        # catches None or empty list
        if not search_results:
         print(f"No search results for query: {query}\n")
         return "No relevant information found."
        # {
        #     "query": query,
        #     "answer": "No relevant information found.",
        #     "sources": []
        #     }
    
        for i ,result in enumerate(search_results):
            print(f"REsult{i+1}: {result}\n")
        
        response = self.response_generator.generate_response(query, search_results)
        return response
    
    def evaluate(
        self, sample_questions: List[Dict[str, str]]
    ) -> List[base_evaluation.EvaluationResult]:
        # Evaluate a list of question/answer pairs.
        questions = [item["question"] for item in sample_questions]
        expected_answers = [item["answer"] for item in sample_questions]

        with ThreadPoolExecutor(max_workers=10) as executor:
            results: List[base_evaluation.EvaluationResult] = list(
                executor.map(
                    self._evaluate_single_question,
                    questions,
                    expected_answers,
                )
            )

        for i, result in enumerate(results):
            result_emoji = "✅" if result.is_correct else "❌"
            print(f"{result_emoji} Q {i+1}: {result.question}: \n")
            print(f"Response: {result.response}\n")
            print(f"Expected Answer: {result.expected_answer}\n")
            print(f"Reasoning: {result.reasoning}\n")
            print("--------------------------------")

        number_correct = sum(result.is_correct for result in results)
        print(f"✨ Total Score: {number_correct}/{len(results)}")
        return results

    def _evaluate_single_question(
        self, question: str, expected_answer: str
    ) -> base_evaluation.EvaluationResult:
        # Evaluate a single question/answer pair.
        response = self.process_query(question)
        return self.evaluator.evaluate(question, response, expected_answer)

        






























































