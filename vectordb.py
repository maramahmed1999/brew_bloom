import json
import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDINGS_FILE = "output/chunks_with_embeddings.json"
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "brew_bloom_docs"


def run():
    if not os.path.exists(EMBEDDINGS_FILE):
        print(f"embeddings file not found: {EMBEDDINGS_FILE}")
        return

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as f:
        items = json.load(f)

    if not items:
        print("embeddings file is empty. No data to store in Qdrant.")
        return

    # The vector size is determined by the length of the embedding of the first item
    vector_size = len(items[0]["embedding"])

    # Run Qdrant locally in a folder on the hard drive without a server
    client = QdrantClient(path=QDRANT_PATH)

    # If the collection already exists, delete it and create a new one to avoid duplication during testing
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    points = []
    for item in items:
        # Qdrant prefers IDs to be UUIDs or integers; we save the original chunk_id in the payload
        point_id = str(uuid.uuid4())
        payload = {
            "chunk_id": item.get("chunk_id"),
            "document_id": item.get("document_id"),
            "document_type": item.get("document_type"),
            "content": item.get("content", ""),
        }
        points.append(
            PointStruct(
                id=point_id,
                vector=item["embedding"],
                payload=payload,
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    count = client.count(collection_name=COLLECTION_NAME, exact=True).count
    print(f"stored {count} points successfully in Qdrant inside '{QDRANT_PATH}' under the name '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    run()