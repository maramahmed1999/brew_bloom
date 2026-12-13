import json, os, re, fitz, tiktoken

PDF_FILES = [
    {"path": "data/company_profile.pdf", "document_id": "company_profile_001", "document_type": "company_profile"},
    {"path": "data/business_strategy.pdf", "document_id": "business_strategy_001", "document_type": "business_strategy"},
    {"path": "data/company_policies.pdf", "document_id": "company_policies_001", "document_type": "company_policies"},
]

OUTPUT_FOLDER = "output"
CHUNK_SIZE = 200
ENC = tiktoken.get_encoding("cl100k_base")
tokens_len = lambda t: len(ENC.encode(t))


def page_to_units(page):
    units = []
    table_rects = []

    for t in page.find_tables().tables:
        rect = fitz.Rect(t.bbox)
        table_rects.append(rect)
        rows = t.extract()
        if rows:
            headers = [re.sub(r"\s+", " ", str(c or "")).strip() for c in rows[0]]
            for r in rows[1:]:
                vals = [re.sub(r"\s+", " ", str(c or "")).strip() for c in r]
                if any(vals):
                    units.append((rect.y0, rect.x0, "[Table Row] " + " | ".join(f"{h}: {v}" for h, v in zip(headers, vals))))

    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        rect = fitz.Rect(x0, y0, x1, y1)
        if any(not (rect & tr).is_empty for tr in table_rects):
            continue
        clean = re.sub(r"\s+", " ", text).strip()
        for i, sent in enumerate(re.split(r"(?<=[.!?؟])\s+", clean)):
            if sent.strip():
                units.append((y0 + i * 0.1, x0, sent.strip()))

    units.sort(key=lambda u: (u[0], u[1]))
    return [u[2] for u in units]


def chunk_units(units, limit=CHUNK_SIZE):
    chunks, buf = [], []
    for u in units:
        candidate = "\n".join(buf + [u])
        if buf and tokens_len(candidate) > limit:
            chunks.append("\n".join(buf))
            buf = [buf[-1], u]  #one line overlap to maintain context
        else:
            buf.append(u)
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def run():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    all_chunks = []

    for item in PDF_FILES:
        if not os.path.exists(item["path"]):
            continue
        doc = fitz.open(item["path"])
        units = [u for page in doc for u in page_to_units(page)]
        doc.close()

        file_chunks = [
            {
                "chunk_id": f"{item['document_id']}_chunk_{i}",
                "chunk_index": i,
                "document_id": item["document_id"],
                "document_type": item["document_type"],
                "content": c,
                "token_count": tokens_len(c),
            }
            for i, c in enumerate(chunk_units(units), 1)
        ]
        all_chunks.extend(file_chunks)

        with open(os.path.join(OUTPUT_FOLDER, f"{item['document_type']}_chunks.json"), "w", encoding="utf-8") as f:
            json.dump(file_chunks, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUTPUT_FOLDER, "all_chunks.json"), "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    run()