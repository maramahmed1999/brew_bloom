# Brew & Bloom RAG Knowledge Assistant

A retrieval-augmented generation (RAG) pipeline that answers questions about **Brew & Bloom**, a specialty coffee and botanical cafe brand, using only its company documents. It is the knowledge base layer of a Business Intelligence MVP.

> Brew & Bloom's documents are sample data created for this project. Prices, targets and policies are illustrative.

## How it works

```
PDF documents
  -> ingestion.py    extract text and table rows, split into chunks
  -> embedding.py    embed each chunk with Gemini
  -> vectordb.py     store vectors in a local Qdrant database

Question
  -> retriever.py    embed the question, fetch the closest chunks
  -> generator.py    answer from those chunks only, citing chunk IDs
```

## Data

| File | `document_type` | Contents |
|---|---|---|
| `data/company_profile.pdf` | `company_profile` | Brand overview, vision, mission, values, menu, service standards |
| `data/business_strategy.pdf` | `business_strategy` | Objectives, targets, KPI formulas, trade-off rules |
| `data/company_policies.pdf` | `company_policies` | Sales, pricing, customer service, waste and escalation rules |

## Project structure

```
.
├── data/                 # the three PDFs
├── output/               # generated chunks and embeddings
├── qdrant_db/            # generated local vector database
├── ingestion.py
├── embedding.py
├── vectordb.py
├── retriever.py
├── generator.py
├── .env                  # your API key (never commit)
└── README.md
```

## Setup

Requires Python 3.10 or later and a Gemini API key.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install google-genai qdrant-client python-dotenv pymupdf tiktoken
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY="your-api-key-here"
```

Add this to `.gitignore`:

```
.env
output/
qdrant_db/
.venv/
```

## Run

Run these from the project root, in order:

```bash
python ingestion.py     # writes output/all_chunks.json
python embedding.py     # writes output/chunks_with_embeddings.json
python vectordb.py      # builds the brew_bloom_docs collection
python generator.py     # asks a sample question
```

Run the first three again whenever a PDF changes. `vectordb.py` deletes and rebuilds the collection, so it does not create duplicates.

`ingestion.py` skips any PDF it cannot find without warning, so check that all three are in `data/`.

## Usage

```python
from generator import generate_answer

result = generate_answer("What is the maximum discount on drinks?")
print(result["answer"])

# Search one document only
result = generate_answer(
    "What is Cairo's monthly Latte benchmark?",
    document_type="business_strategy",
)
```

## Configuration

| Setting | Value | File |
|---|---|---|
| Chunk size | 200 tokens (`cl100k_base`), one unit of overlap | `ingestion.py` |
| Embedding model | `gemini-embedding-001` | `embedding.py`, `retriever.py` |
| Similarity | Cosine | `vectordb.py` |
| Collection | `brew_bloom_docs` (local, in `./qdrant_db`) | `vectordb.py`, `retriever.py` |
| Generation model | `gemini-3.5-flash-lite`, temperature 0.2 | `generator.py` |
| Chunks retrieved | 5 from `generate_answer` | `generator.py` |

A "unit" is a sentence, text fragment or table row. Table rows are stored as `[Table Row] header: value | ...` so each value keeps its column name.

## Testing

The system was tested manually with the questions below and **passed, answering correctly**. For questions outside the documents, the correct behaviour is to say the information is not available.

### General questions

| # | Question | Expected answer | Source |
|---|---|---|---|
| 1 | What is Brew & Bloom, and where does it operate? | Specialty coffee and botanical cafe; Cairo and Giza | Profile |
| 2 | What are the company's core values? | Craft & Quality, Consistency, Hospitality, Sustainability, Operational Discipline | Profile |
| 3 | What are the current strategic objectives? | Revenue growth, branch profitability, customer satisfaction, waste reduction | Strategy |
| 4 | How should staff handle a complaint about a drink? | Listen, apologise, remake once for free, log it; replacement or refund if still unhappy | Policies |
| 5 | How is stock rotated to limit waste? | FIFO, earliest-expiring stock first where dates differ | Policies |

### Specific questions

| # | Question | Expected answer | Source |
|---|---|---|---|
| 1 | What is the maximum discount on drinks? | 15%; total discounts at most 5% of monthly gross sales | Policies |
| 2 | What is Cairo's monthly Latte benchmark? | 2,400 units | Strategy |
| 3 | Giza's Customer Rating is 3.9. What happens? | Red: recovery plan within 48 hours, Operations Manager informed, weekly checks | Policies |
| 4 | A branch sold 2,400 Lattes and wasted 100. What is the Waste Rate and status? | 4.0%, Amber | Strategy |
| 5 | Sales are up but Waste Rate is above 5%. Should we promote more? | No. Fix preparation, batching and ordering first | Strategy, Policies |

### Questions not in the documents

| # | Question | Expected behaviour |
|---|---|---|
| 1 | What are the opening hours of the Giza branch? | Not available |
| 2 | What is the street address of the Cairo branch? | Not available |
| 3 | Who founded Brew & Bloom? | Not available |
| 4 | Does Brew & Bloom have a loyalty program? | Not available |
| 5 | What is a barista's monthly salary? | Not available |