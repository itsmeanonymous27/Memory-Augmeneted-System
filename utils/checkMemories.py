import chromadb
import json
import os

def check(idx, output_dir):
    client = chromadb.PersistentClient(
        path="/home/shreya/Harshit/TripCraft/memory/chroma_db"
    )
    collection = client.get_collection("memories")
    data = collection.get(include=["documents", "metadatas"])

    # Structure the data cleanly as a list of objects
    exported_memories = []
    for i, memory_id in enumerate(data["ids"]):
        exported_memories.append({
            "id": memory_id,
            "content": data["documents"][i],
            "metadata": data["metadatas"][i],
        })
    
    # Save to a single JSON file
    output_file = f"{idx}_memories_export.json"
    with open(os.path.join(output_dir,output_file), "w", encoding="utf-8") as f:
        json.dump(exported_memories, f, indent=2, default=str, ensure_ascii=False)

    print(f"Successfully exported {len(exported_memories)} memories to {output_file}")
