'''
LanceDB supports two main types of search:

1. Exact search

Computes distance between query vector and all stored vectors

Distance metrics: cosine similarity, dot product, or L2 distance

Pros: 100% accurate

Cons: Slow for large datasets

2. Approximate Nearest Neighbor (ANN)

Uses HNSW (Hierarchical Navigable Small World graphs)

Faster for millions of vectors

Slight approximation, but very accurate in practice

So algorithm behind self.datastore.search() 
in LanceDB = ANN (HNSW) or exact cosine/L2 distance.



Rerank done: 
->Cohere model converts query and documents into embeddings internally.

->It calculates semantic relevance between query and each document.

->Assigns a relevance score to each chunk.

->Sorts chunks by relevance.

'''
import os

from src.interface.base_datastore import BaseDatastore
from src.interface.base_retriever import BaseRetriever
import cohere
import time
from sentence_transformers import CrossEncoder
# from dotenv import load_dotenv
# load_dotenv()
# cohere_api_key=os.getenv("cohere_api_key")

model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

class Retriever(BaseRetriever):
    def __init__(self, datastore: BaseDatastore):
        self.datastore = datastore

    def _rerank(self, query, search_results, top_k=10):
        # search_results is a list of strings
        scores = model.predict([[query, doc] for doc in search_results])
        ranked = sorted(zip(scores, search_results), reverse=True)
        return [doc for score, doc in ranked[:top_k]]

    
    def search(self, query: str, top_k: int = 10) -> list[str]:
        search_results = self.datastore.search(query, top_k=top_k * 3)
        # top_k=number of final chunks to return
        reranked_results = self._rerank(query, search_results, top_k=top_k)
        return reranked_results



    






