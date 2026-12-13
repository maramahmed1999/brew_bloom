import json
import os
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv()

CHUNKS_FILE = "output/all_chunks.json"
EMBEDDINGS_OUT = "output/chunks_with_embeddings.json"
MODEL_NAME = "gemini-embedding-001"


client = genai.Client()


def embed_document_text(text: str) -> list[float]:
    res = client.models.embed_content(
        model=MODEL_NAME,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return res.embeddings[0].values


def embed_query_text(query: str) -> list[float]:
    res = client.models.embed_content(
        model=MODEL_NAME,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return res.embeddings[0].values


def run():
    if not os.path.exists(CHUNKS_FILE):
        print(f"chunks file not found: {CHUNKS_FILE}")
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embedded_chunks = []
    for idx, ch in enumerate(chunks, start=1):
        vector = embed_document_text(ch["content"])
        item = dict(ch)
        item["embedding"] = vector
        embedded_chunks.append(item)

        time.sleep(1)
        if idx % 10 == 0 or idx == len(chunks):
            print(f"working on embedding for {idx} of {len(chunks)}")

    os.makedirs(os.path.dirname(EMBEDDINGS_OUT), exist_ok=True)
    with open(EMBEDDINGS_OUT, "w", encoding="utf-8") as f:
        json.dump(embedded_chunks, f, ensure_ascii=False)

    print(f"embeddings saved to {EMBEDDINGS_OUT}")


if __name__ == "__main__":
    run()
