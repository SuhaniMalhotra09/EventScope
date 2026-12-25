# EventScope

EventScope is a long-term project for temporal news intelligence and evidence tracking. It is intended to help collect news coverage over time, organize the evidence behind events and claims, and make changes in reporting easier to examine.

The project is being developed in small, testable milestones. The first milestone is a simple news-ingestion pipeline using the GDELT DOC API. This repository is currently a project scaffold; it does not yet contain an application or a working ingestion pipeline.

## Goals

- Collect news article metadata from a documented source such as the GDELT DOC API.
- Keep source records and processing steps organized so results can be traced back to their origin.
- Prepare a modular foundation for text processing, event analysis, and evidence tracking.
- Build toward an API and web interface only after the ingestion and data foundations are established.

## Planned architecture

The planned architecture separates responsibilities so each part can be developed and understood independently:

```text
GDELT DOC API
      |
      v
src/ingestion       Fetch and normalize source records
      |
      v
data/raw            Preserve fetched source data locally
      |
      v
src/preprocessing   Clean and prepare text and metadata
      |
      v
src/clustering      Group related coverage and events
      |
      v
src/evaluation      Check data quality and analysis results
      |
      v
PostgreSQL + pgvector (planned) -> FastAPI (planned) -> React (planned)
```

This is a direction for future work, not a description of features that already exist. The current Python foundation is intended to use Python 3.11, Pandas, NumPy, and Requests. NLP tools (spaCy, scikit-learn, and later Sentence Transformers), PostgreSQL with pgvector, FastAPI, and React are planned for later milestones.

## Repository layout

```text
.
├── data/
│   ├── processed/    # Derived data created by future pipeline steps
│   └── raw/          # Local source data; ignored by Git
├── notebooks/        # Exploratory analysis notebooks
├── reports/          # Generated reports; ignored by Git
├── src/
│   ├── clustering/   # Future event and coverage grouping
│   ├── evaluation/   # Future quality checks and evaluation
│   ├── ingestion/    # First milestone: GDELT API ingestion
│   └── preprocessing/# Future text and metadata preparation
├── tests/            # Automated checks as features are added
├── .env              # Local configuration and secrets (not committed)
├── .gitignore        # Files and local data Git should ignore
└── requirements.txt  # Current Python dependencies
```

## Development milestones

1. **Project initialization** — establish the repository layout, dependency list, and project documentation.
2. **GDELT ingestion** — request records from the GDELT DOC API, handle API responses and errors, and save normalized results under `data/raw/`.
3. **Data validation and preprocessing** — validate fields, remove or flag unusable records, and prepare text and timestamps for analysis.
4. **Storage foundation** — define durable schemas and add PostgreSQL and pgvector when persistence and similarity search are needed.
5. **NLP and temporal analysis** — add topic or event grouping, embeddings, and evaluation in focused modules.
6. **Service and interface** — expose useful operations through FastAPI and build a React interface once the data workflow is stable.

## Getting started

Use the existing Python 3.11 virtual environment from the project root. To install the currently listed dependencies when you are ready:

```bash
python -m pip install -r requirements.txt
```

No packages are installed as part of initializing this project. Keep API settings and credentials in the local `.env` file; do not commit that file. Save downloaded or generated datasets under `data/`, which is excluded from Git.

## Current status

The repository is initialized with a directory scaffold and dependency and Git-ignore configuration. The GDELT API client, data schema, tests, database, and user interface remain future work.
