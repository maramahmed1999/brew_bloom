from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever import retrieve_chunks

load_dotenv()

GENERATION_MODEL = "gemini-3.5-flash-lite"


def build_context(hits) -> str:
    if not hits:
        return "No relevant context was retrieved."

    blocks = []
    for idx, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        doc_type = payload.get("document_type", "unknown")
        chunk_id = payload.get("chunk_id", f"chunk_{idx}")
        content = payload.get("content", "").strip()
        blocks.append(
            f"[Source {idx} | doc_type: {doc_type} | chunk_id: {chunk_id} | score: {hit.score:.4f}]\n{content}"
        )

    return "\n\n---\n\n".join(blocks)


def generate_answer(
    query: str,
    top_k: int = 5,
    document_type: str | None = None,
    model: str = GENERATION_MODEL,
) -> dict:
    # Step 1: Retrieve relevant chunks from Qdrant via retriever.py
    hits = retrieve_chunks(
        query=query,
        top_k=top_k,
        document_type=document_type,
    )

    # Step 2: Format retrieved chunks into context for the LLM
    context_text = build_context(hits)

    prompt = f"""You are a helpful assistant answering questions using ONLY the provided company documents context.
Rules:
1. Rely strictly on the facts in the context. Do not guess or add outside information.
2. If the answer is not clearly stated in the context, say that the information is not available in the provided documents.
3. Cite the relevant chunk_id(s) when answering.

Context:
{context_text}

Question:
{query}
"""

    # Step 3: Generate the final response
    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )

    return {
        "answer": response.text,
        "hits": hits,
    }


if __name__ == "__main__":
    question = "What is the street address of the Cairo branch?"
    result = generate_answer(question, top_k=5)

    print("=== Answer ===")
    print(result["answer"])
    print("\n=== Retrieved Sources ===")
    for hit in result["hits"]:
        payload = hit.payload or {}
        print(f"- {payload.get('chunk_id')} ({payload.get('document_type')}) | score={hit.score:.4f}")
        