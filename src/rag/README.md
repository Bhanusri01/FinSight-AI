# FinSight Financial Document RAG

## Architecture

`research/documents/*.pdf` → page-level PDF extraction (`src/ingestion/document_loader.py`) → page-aware overlapping chunks (`chunking.py`) → local embeddings and persistent ChromaDB (`vector_store.py`) → semantic retrieval (`retriever.py`) → cited Gemini/OpenAI answer generation (`rag_pipeline.py`). Retrieval and evaluation work without an API key or generative model.

## Ingestion

Place only public financial reports or public financial policy documents in `research/documents/`. `load_documents()` scans all PDFs, skips unreadable or text-empty PDFs with a warning, and returns nonempty page text with 1-based page numbers, filenames, and a SHA-256 document identity. It does not OCR scanned/image-only PDFs. The loader does not fetch documents from the internet.

Example:

```python
from src.ingestion.document_loader import load_documents
from src.rag.chunking import chunk_pages
from src.rag.vector_store import VectorStore

pages = load_documents()
chunks = chunk_pages(pages, chunk_size=1000, overlap=150)
store = VectorStore()  # data/vector_store/
new_count = store.add_chunks(chunks)
```

Re-ingesting the same content yields the same chunk IDs and inserts zero duplicates. Different versions with different content receive a new document hash.

## Chunking

Pages are chunked independently to keep page citations accurate. The splitter normalizes whitespace, favors sentence/semicolon boundaries, enforces a configurable character window, and repeats a configurable overlap to retain local context. Defaults are 1,000 characters and 150 characters of overlap.

## Embeddings and vector database

`SentenceTransformerEmbedder` lazily loads `sentence-transformers/all-MiniLM-L6-v2` and normalizes embeddings. The package/runtime is installed through `requirements.txt`; model weights are downloaded from Hugging Face only when the real embedder is first used. There is no generative model download. ChromaDB persists vectors at `data/vector_store/` using cosine distance. `VectorStore` accepts an injected encoder for tests and offline integrations.

## Retrieval and answer generation

`Retriever` supports top-k selection, Chroma metadata filters, and a default cosine similarity cutoff of 0.5 (configurable). It searches up to ten times the requested result count (minimum 25 candidates), retains qualifying semantic matches or lower-scoring candidates with strong exact-term overlap, reranks using similarity and overlap, lightly favors an exact report-year match, and returns at most one chunk per source/page. Each result includes source and page. No matches return an insufficiency response before calling an LLM. With evidence, its prompt requests a concise direct answer restricted to supplied passages and requires `[document name, p. N]` citations. Missing or unsupported citations and numeric claims not present in retrieved context are rejected with the insufficiency response.

The selected provider is isolated behind `ChatProvider`. Gemini is selected by default; configure `FINSIGHT_LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and optionally `GEMINI_MODEL` (default `gemini-3.5-flash-lite`). Set `FINSIGHT_LLM_PROVIDER=openai` and `OPENAI_API_KEY` to use OpenAI instead. No key is stored in code or files. A custom provider can be supplied for another compatible service.

## Shared live provider configuration

RAG, Text-to-SQL, and the optional LangGraph router use `src/llm/config.py` and `src/llm/providers.py`. Credential precedence is process environment, Streamlit secrets, then project `.env`; placeholders are ignored. Gemini uses `GEMINI_API_KEY`, OpenAI uses `OPENAI_API_KEY`; set `FINSIGHT_LLM_PROVIDER` to choose (defaults to `gemini`). `FINSIGHT_LLM_TIMEOUT_SECONDS` is 1–300 seconds (default 30). Gemini retries are disabled so quota failures do not trigger repeated free-tier requests. Provider errors are sanitized; available usage/latency metrics are returned. The UI displays selected provider/model and request outcomes without credentials. No API calls occur at app startup.

To opt into live integration checks, configure a provider key, set `FINSIGHT_RUN_LIVE_LLM=1`, and run `python -m pytest -q --run-live-llm tests/test_live_llm.py`. Both the env flag and CLI switch are required. The tests cover grounded RAG generation, guarded SQL generation, and graph routing; they make up to three requests. Live evaluation may incur API cost and is separate from deterministic tests.

## Deterministic tests and evaluation

```powershell
.\venv\Scripts\python.exe -m pytest -q tests/test_rag.py src/evaluation/test_rag.py
```

The included corpus contains four unmodified RBI Annual Report chapters: the 2024–25 Accounts chapter and the 2025–26 Economic Review, Regulation/Supervision/Financial Stability, and Accounts chapters. See the [RBI Annual Report 2024–25 page](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx?Id=1442) and [RBI Annual Report 2025–26 page](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx) for official sources and attribution. The selected provider's key is only needed when generating an answer from retrieved evidence.

The current 11-question retrieval benchmark reports Precision@5 **0.24**, Recall@5 **0.65**, MRR **0.79**, source-document accuracy **0.60**, and empty retrieval for its one out-of-corpus case **1.00**. See the [full evaluation report](../../experiments/evaluation/evaluation_20261219T065400915244Z.md). These small-set retrieval measures do not assess generated answer correctness.

To create or update the persistent index:

```powershell
$env:HF_HUB_OFFLINE = '1'  # optional when MiniLM weights are already cached
.\venv\Scripts\python.exe -m src.rag.ingest_documents
```

`tests/test_rag.py` checks PDF edge handling, page metadata, overlap, Chroma persistence/search/filtering, duplicate prevention, and no-context refusal with deterministic test embeddings. `src/evaluation/test_rag.py` defines answerable, unanswerable, multi-section, and misleading question classes plus deterministic retrieval-term/source, citation-provenance, grounding, and refusal checks. The evaluation does not depend on an LLM judge.
