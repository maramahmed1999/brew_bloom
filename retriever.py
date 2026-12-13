from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

load_dotenv()

QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "brew_bloom_docs"
EMBEDDING_MODEL = "gemini-embedding-001"


def embed_query(client: genai.Client, query: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def retrieve_chunks(
    query: str,
    top_k: int = 4,
    document_type: str | None = None,
    qdrant_path: str = QDRANT_PATH,
    collection_name: str = COLLECTION_NAME,
):
    gemini_client = genai.Client()
    qdrant_client = QdrantClient(path=qdrant_path)

    try:
        query_vector = embed_query(gemini_client, query)

        query_filter = None
        if document_type:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_type",
                        match=MatchValue(value=document_type),
                    )
                ]
            )

        results = qdrant_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return results.points
    finally:
        qdrant_client.close()