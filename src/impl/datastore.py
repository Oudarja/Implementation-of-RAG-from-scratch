import pyarrow as pa
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor
from typing import List
import lancedb
from lancedb import Table
from src.interface.base_datastore import BaseDatastore, DataItem


class DataStore(BaseDatastore):
    DB_PATH = "data/sample-lancedb"
    DB_TABLE_NAME = "rag-table"

    def __init__(self):
        self.vector_dimensions = 384
        # Connect to LanceDB
        self.vector_db = lancedb.connect(self.DB_PATH)
        self.table = self._get_table()

        # All-roberta-large-v1 dimension
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def reset(self) -> Table:
        # Drop table if it exists
        try:
            self.vector_db.drop_table(self.DB_TABLE_NAME)
        except Exception:
            print("Unable to drop table; assuming it does not exist.")

        # Create schema
        schema = pa.schema([
            pa.field("vector", pa.list_(pa.float32(), self.vector_dimensions)),
            pa.field("content", pa.utf8()),
            pa.field("source", pa.utf8()),
        ])

        # Create table
        self.vector_db.create_table(self.DB_TABLE_NAME, schema=schema)
        self.table = self.vector_db.open_table(self.DB_TABLE_NAME)  # ✅ Use open_table()
        print(f"Table reset/created: {self.DB_TABLE_NAME} in {self.DB_PATH}")
        return self.table
    
    def _get_table(self) -> Table:
        try:
            # Attempt to open the table
            return self.vector_db.open_table(self.DB_TABLE_NAME)
        except Exception as e:
            print(f"Error opening table, resetting datastore: {e}")
            return self.reset()

    def get_vector(self, content: str) -> List[float]:
        """Encode the content to embedding vector."""
        embedding = self.model.encode(content)
        return embedding.tolist()

    def _convert_item_to_entry(self, item: DataItem) -> dict:
        """Convert a DataItem to match table schema."""
        vector = self.get_vector(item.content)
        return {
            "vector": vector,
            "content": item.content,
            "source": item.source,
        }

    def add_items(self, items: List[DataItem]) -> None:
        """Add items to the table."""
        # Convert items to entries in parallel
        with ThreadPoolExecutor(max_workers=8) as executor:
            entries = list(executor.map(self._convert_item_to_entry, items))

        # Merge/insert into table
        self.table.merge_insert("source").when_matched_update_all().when_not_matched_insert_all().execute(entries)

    def search(self, query: str, top_k: int = 5) -> List[str]:
        """Search table for similar vectors."""
        vector = self.get_vector(query)
        results = (
            self.table.search(vector)
            .select(["content", "source"])
            .limit(top_k)
            .to_list()
        )
        return [result.get("content") for result in results]

        
    






              


    


        







