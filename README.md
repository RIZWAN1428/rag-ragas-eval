# rag-ragas-eval

A RAG pipeline built over a Wikipedia article, with two vector stores (FAISS and
ChromaDB) and proper evaluation using RAGAS. I built this to actually *measure*
RAG quality instead of eyeballing answers.

## What it does

Ask a question about the article, and the pipeline retrieves the relevant
passages, feeds them to an LLM, and returns a grounded answer. Then RAGAS scores
how good that whole process was.

**Flow:** Wikipedia → chunk → embed → store (FAISS / Chroma) → retrieve → augment
the prompt → generate with Groq → evaluate with RAGAS.

## Why two vector stores

I wanted to understand both:

- **FAISS** — fast, in-memory index. You store raw vectors and map results back
  to your text yourself. Great for speed, but it's gone when the session ends.
- **ChromaDB** — stores text + vectors + IDs together and persists to disk
  (saved to Google Drive here), so it survives a restart and hands back the text
  directly.

Both return the same ranked chunks; they just trade speed for persistence.

## Evaluation (RAGAS)

RAGAS uses an LLM as a judge to score the pipeline on four metrics. Final scores
on my test questions:

| Metric | Score | What it measures |
|--------|-------|------------------|
| faithfulness | 1.00 | answer stays grounded in the retrieved context (no hallucination) |
| answer_relevancy | 0.97 | answer actually addresses the question |
| context_precision | 0.94 | retrieved chunks are relevant and well-ranked |
| context_recall | 1.00 | retrieval fetched all the info the answer needed |

### What I learned debugging the scores

context_recall first came out at **0.67**. Digging into the per-question scores,
one question scored 0 on recall. The retrieved chunk said the Indus Valley
Civilisation flourished "2600–1900 BCE", but my reference answer said "2500 BCE"
— so RAGAS correctly flagged that the reference claim wasn't supported by the
context. The bug was in my *ground truth*, not the pipeline. Fixing the reference
took recall to **1.00**.

Takeaway: RAGAS is only as trustworthy as your reference answers, and the
per-sample scores are what tell you *where* to look.

## Stack

- Google Colab (free tier)
- Wikipedia API for the source document
- sentence-transformers (all-MiniLM-L6-v2) for embeddings
- FAISS and ChromaDB for vector storage
- Groq (openai/gpt-oss-120b) for answer generation and as the RAGAS judge
- RAGAS for evaluation

## Notes

- Chunking: RecursiveCharacterTextSplitter, 500 chars with 50 overlap.
- Groq free tier allows ~1,000 requests/day, so RAGAS runs are kept small.
- `answer_relevancy` needs `strictness=1` because Groq only supports n=1 per call.
