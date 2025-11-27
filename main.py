import glob
import json
import os
from typing import List
from src.rag_pipeline import RAGPipeline
from src.impl import datastore, evaluator,indexer,response_generator,retriever

DEFAULT_SOURCE_PATH = "sample_data/source/"
DEFAULT_EVAL_PATH = "sample_data/eval/sample_question.json"


def create_pipeline() -> RAGPipeline:
    """Create and return a new RAG Pipeline instance with all components."""
    datastore_ = datastore.DataStore()
    indexer_ = indexer.Indexer()
    retriever_ = retriever.Retriever(datastore=datastore_)
    response_generator_ = response_generator.ResponseGenerator()
    evaluator_ = evaluator.EValuator()
    return RAGPipeline(datastore_, indexer_, retriever_, response_generator_, evaluator_)



def get_files_in_directory(source_path: str) -> List[str]:
    if os.path.isfile(source_path):
        return [source_path]
    return glob.glob(os.path.join(source_path, "*"))


def main():
    pipeline = create_pipeline()
    # ✅ Define source documents and eval questions
    source_path = DEFAULT_SOURCE_PATH
    eval_path = DEFAULT_EVAL_PATH

    document_paths = get_files_in_directory(source_path)

    # ✅ Reset database
    print("🗑️  Resetting the database...")
    pipeline.reset()

    # ✅ Add documents
    print(f"🔍 Adding documents: {', '.join(document_paths)}")
    pipeline.add_documents(document_paths)

    # ✅ Evaluate using sample questions
    print(f"📊 Evaluating using questions from: {eval_path}")
    with open(eval_path, "r") as file:
        sample_questions = json.load(file)
    
    pipeline.evaluate(sample_questions)

    # ✅ Example query (if you want)
    prompt = "What is the main topic of the documents?"
    response = pipeline.process_query(prompt)
    print(f"✨ Response: {response}")

if __name__ == "__main__":
    main()