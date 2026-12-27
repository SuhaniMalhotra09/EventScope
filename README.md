# EventScope

EventScope is a temporal news intelligence and evidence tracking platform. This MVP lets a researcher collect article text, extract structured event information, search the indexed reporting, and ask questions with links back to supporting sources.

## Problem

News coverage changes over time and often describes the same event using different language. It can be hard to compare reports, find the passages behind a claim, and distinguish a supported answer from an unsupported one. EventScope keeps source metadata with each passage and grounds question answering in retrieved article text.

## Architecture

```text
Pasted text / text-based PDF
            |
            v
src/ingestion + src/preprocessing
  normalize metadata, clean text, split into chunks
            |
            +------> Groq API: article summary, event, entities, claims, developments
            |
            v
Sentence Transformers -> ChromaDB (local persistent vector store)
            |
            v
semantic retrieval -> Groq API -> answer + passage ID citations
            |
            v
        Streamlit dashboard
```

## Technology

- Python 3.11 and Streamlit
- Groq API for structured extraction, summaries, briefings, and evidence-grounded answers, accessed through the OpenAI Python SDK's compatible chat completions endpoint
- Sentence Transformers (`all-MiniLM-L6-v2` by default) for local embeddings
- ChromaDB for local persistent vector storage
- PyMuPDF for extracting text and title metadata from PDFs
- Pydantic for validating article analysis and answer objects

## Implemented features

- Paste article text with title, URL, and publication date, or upload text-based PDFs.
- Clean article text, split it into overlapping word chunks, and preserve source metadata on every chunk.
- Avoid duplicate ingestion using a stable article ID based on the URL, or text when no URL is provided.
- Extract summaries, event names, entities, claims, and developments as Pydantic-validated output.
- Generate local sentence embeddings and persist them in ChromaDB.
- Retrieve semantically relevant passages and ask the configured Groq model to answer from those passages.
- Filter citations to retrieved passage IDs and mark responses insufficient when no valid source passage is cited. Citation membership does not independently prove that a passage supports a claim.
- Group articles using a simple greedy embedding similarity method and generate consolidated briefings.
- Keep focused tests for chunking, retrieval metadata, and source attribution.

## Project layout

```text
app.py                   Streamlit dashboard
src/ingestion/           Pasted article and PDF extraction
src/preprocessing/       Text cleanup and chunking
src/embeddings/          Lazy Sentence Transformers wrapper
src/retrieval/           Chroma storage, search and citation checks
src/llm/                 Groq calls through the OpenAI-compatible SDK
src/event_analysis/      Consolidated event briefing
src/clustering/          Similarity-based article grouping
src/models.py            Shared Pydantic models
tests/                   Unit tests
data/chroma/             Local persistent vector database (Git ignored)
data/processed/article_analyses.json  Persisted article records and analyses (Git ignored)
```

## Installation

From the project root, activate the existing virtual environment and install dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first embedding operation may download the Sentence Transformers model from its configured model source. This MVP needs network access for that initial model download and for Groq API requests.

## Setup

Make a local environment file and add your Groq key:

```bash
cp -n .env.example .env
```

If `.env` already exists, keep it and add or update `GROQ_API_KEY` and `GROQ_MODEL` there. Set `GROQ_API_KEY` to your own key without committing the file. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`, an active Groq model ID at the time this MVP was updated. You can choose another currently available Groq model by setting `GROQ_MODEL`; consult Groq's [supported models](https://console.groq.com/docs/models) because model availability can change. The app uses Groq's OpenAI-compatible API endpoint (`https://api.groq.com/openai/v1`) with the existing OpenAI Python SDK. You can also set `EVENTSCOPE_DATA_DIR` and `EVENTSCOPE_EMBEDDING_MODEL`. `.env` is excluded from Git. The app loads it on startup.

## Run

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the local URL printed by Streamlit. Add articles under **Add articles**, press **Analyse articles**, then use **Event intelligence** or **Ask the evidence**. The vector database persists under `data/chroma/` by default.

Run tests with:

```bash
python -m pytest
```

## Limitations and next improvements

- PDF extraction requires selectable text; scanned PDFs need OCR.
- The first embedding model load requires downloading model files. Later starts can use the local cache.
- The app sends article text and retrieved passages to Groq. Do not submit material you are not allowed to share with that service.
- Groq free-tier limits apply and can change; requests may be rate limited. `GROQ_MODEL` must be an active model available to your account.
- Similarity clustering is a greedy MVP heuristic, not a robust event resolution system.
- Publication date and URL are user supplied for pasted articles; PDF metadata may be missing or inaccurate.
- The app stores vectors locally and has no authentication, multi-user access controls, or deletion UI.
- Existing Chroma article text is restored after restart. Article analyses are saved locally after this persistence support is added; older analyses that existed only in a prior Streamlit session must be generated once again with **Analyse articles**.
- Structured model output can still be incomplete or mistaken. Users should inspect the cited passages and original reporting.
- Future work: better deduplication, OCR, date and entity normalization, adjustable retrieval thresholds, event timelines, stronger evaluation, and deployment hardening.
