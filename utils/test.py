
        # test_memories = [
        #     "The traveler enjoys scuba diving and underwater exploration.",
        #     "The traveler prefers coastal destinations and island hopping.",
        #     "The traveler enjoys trekking and outdoor adventure activities."
        # ]
        # test_memories = [
        #     "The traveler enjoys scuba diving and underwater exploration.",
        #     "The traveler enjoys snorkeling and exploring coral reefs.s"
        # ]

        # print("\n=== ADDING MEMORIES ===")

        # memory_ids = []

        # for content in test_memories:
        #     memory_id = memory.add_note(content)
        #     memory_ids.append(memory_id)

        #     note = memory.read(memory_id)

        #     print(f"\nID: {memory_id}")
        #     print("Content:", note.content)
        #     print("Keywords:", note.keywords)
        #     print("Context:", note.context)
        #     print("Tags:", note.tags)

        # print("\n=== STORAGE VERIFICATION ===")
        # print("In-memory count:", len(memory.memories))
        # print("ChromaDB count:", memory.retriever.collection.count())

        # print("\n=== RETRIEVAL TEST ===")

        # query = "What adventure and water activities does the traveler enjoy?"

        # retrieved_text, retrieved_ids = memory.find_related_memories(
        #     query, k=3
        # )

        # print("Query:", query)
        # print("Retrieved IDs:", retrieved_ids)
        # print("Retrieved memories:\n", retrieved_text)

        # print("\n=== TEST COMPLETE ===")
