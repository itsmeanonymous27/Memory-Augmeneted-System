import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from A_mem_sys.agentic_memory.memory_system import AgenticMemorySystem
from A_mem_sys.agentic_memory.retrievers import ChromaRetriever

class Memory_Manager:
    def __init__(self,
                emb_model_name: str = 'all-MiniLM-L6-v2',
                llm_backend: str = "sglang",
                llm_model: str = "Qwen/Qwen3.8-27B-NVFP4") -> None:
        
        r = ChromaRetriever(
            collection_name="memories",
            model_name="all-MiniLM-L6-v2"
        )

        r.client.delete_collection("memories")

        r.collection = r.client.create_collection(
            name="memories",
            embedding_function=r.embedding_function
        )

        print("Collections:", [c.name for c in r.client.list_collections()])
        print("A-Mem memory count:", r.collection.count())

        self.memory = AgenticMemorySystem(
            model_name=emb_model_name,
            llm_backend=llm_backend,
            llm_model=llm_model,
            sglang_host="http://localhost",
            sglang_port=30000,
            evo_threshold=100
        )

        print("\n=== INITIAL STATE ===")
        print("In-memory:", len(self.memory.memories))
        print("ChromaDB:", self.memory.retriever.collection.count())

    def add_memory(self,query, user_id,persona=None, time=None)->None:
        if persona is None:
            content = f"User: {user_id} User_Text: {query}"
        else:
            content = (
                f"User: {user_id} "
                f"User_Persona: {persona} "
                f"User_Text: {query}"
            )
            
        self.memory.add_note(content, time)

        print("In-memory count:", len(self.memory.memories))
        print("ChromaDB count:", self.memory.retriever.collection.count())

    def retrieve_memory(self,query, user_id=0, persona=None, top_k=5):
        search_query = f"User: {user_id} "

        if persona:
            search_query += f"User_Persona: {persona} "

        search_query += f"User_Text: {query}"

        memories = self.memory.find_related_memories_json(
            search_query,
            k=top_k
        )
        if not memories:
            return []

        return json.dumps(memories, indent=4, ensure_ascii=False)
