# EventScope MVP — Development Status

## Implemented

- Article text and text-based PDF ingestion
- Text cleaning and overlapping chunk creation
- Local sentence-transformer embeddings and ChromaDB storage
- Structured article analysis and evidence-based question answering through Groq
- Passage-ID citation validation
- Similarity-based article grouping and consolidated briefings
- Local persistence for article analyses
- Streamlit dashboard and automated tests

## Verification notes

The latest recorded automated test run passed 28 tests. Syntax compilation and `git diff --check` also passed in that verification run.

A live Groq API session and a complete interactive dashboard session were not verified in that run. Treat those as manual checks rather than assuming the automated tests prove end-to-end operation.

## Known MVP limitations

- Scanned PDFs are not OCR-processed; PDF ingestion expects selectable text.
- Similarity grouping uses a simple greedy heuristic.
- LLM-generated structured information can be incomplete or incorrect and should be checked against the original passages.
- Article analyses are persisted locally; generated briefing outputs are not currently persisted.
- The app does not yet provide authentication or multi-user access controls.

This file records the current MVP state, not a claim that the project is production-ready.
