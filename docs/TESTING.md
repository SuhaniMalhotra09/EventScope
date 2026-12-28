# Testing EventScope

Run these commands from the repository root.

## 1. Create and activate an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 3. Configure the API

Copy `.env.example` to `.env` and add your own `GROQ_API_KEY`. Keep `.env` private; it must not be committed.

```bash
cp -n .env.example .env
```

## 4. Run the automated tests

```bash
python -m pytest -q
```

The automated tests cover selected application components and do not, by themselves, verify a live Groq request or a complete interactive Streamlit session.

## 5. Start the dashboard

```bash
streamlit run app.py
```

The first embedding run may need network access to download the configured Sentence Transformers model. Live LLM features also require a working Groq API key and an available model.
