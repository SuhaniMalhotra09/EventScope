"""Streamlit dashboard for the EventScope evidence workspace."""

import streamlit as st
from dotenv import load_dotenv

from src.clustering.events import cluster_articles
from src.event_analysis.briefing import build_briefing
from src.ingestion.articles import article_from_pdf, article_from_text
from src.llm.client import LLMService
from src.persistence.analyses import AnalysisRepository
from src.retrieval.store import ArticleStore

load_dotenv()
st.set_page_config(page_title="EventScope", page_icon="📰", layout="wide")


@st.cache_resource
def get_store():
    return ArticleStore()


def get_llm():
    return LLMService()


if "articles" not in st.session_state:
    st.session_state.articles = {}
if "analyses" not in st.session_state:
    st.session_state.analyses = {}
analysis_repository = AnalysisRepository()

st.title("📰 EventScope")
st.caption("News intelligence grounded in your source material")

try:
    store = get_store()
except Exception as exc:
    store = None
    st.error(f"Vector store could not start: {exc}")

indexed_article_metric = None
if store:
    with st.sidebar:
        st.header("Workspace")
        indexed_article_metric = st.empty()
        indexed_article_metric.metric("Indexed articles", len(store.articles()))
        st.caption("Article text and embeddings are stored locally in data/chroma.")

    if not st.session_state.get("_indexed_articles_restored", False):
        try:
            persisted = analysis_repository.load()
        except ValueError as exc:
            persisted = {}
            st.warning(f"Saved analyses could not be loaded; indexed article text is still available. Details: {exc}")
        for indexed_article in store.articles_with_text():
            saved_record = persisted.get(indexed_article.id)
            if saved_record:
                article, analysis = saved_record
                st.session_state.articles[article.id] = article
                st.session_state.analyses[article.id] = analysis
            else:
                st.session_state.articles.setdefault(indexed_article.id, indexed_article)
        st.session_state._indexed_articles_restored = True

home, ingest, events, ask = st.tabs(["Overview", "Add articles", "Event intelligence", "Ask the evidence"])

with home:
    st.subheader("Evidence workspace")
    st.write("Add reporting, extract structured claims and developments, then ask questions with source-linked evidence.")
    st.info("Start in **Add articles**. PDF uploads must contain selectable text; scanned PDFs need OCR, which is not included.")
    if store:
        inventory = store.articles()
        if inventory:
            st.markdown("#### Indexed sources")
            for item in inventory:
                label = f"{item['title']} · {item.get('published_date') or 'date unknown'}"
                if item.get("url"):
                    st.markdown(f"- [{label}]({item['url']})")
                else:
                    st.markdown(f"- {label}")
        else:
            st.caption("No articles indexed yet.")

with ingest:
    st.subheader("Add news articles")
    paste_tab, pdf_tab = st.tabs(["Paste article", "Upload PDFs"])
    with paste_tab:
        with st.form("paste_article"):
            title = st.text_input("Title")
            url = st.text_input("Source URL")
            published = st.date_input("Publication date", value=None)
            body = st.text_area("Article text", height=260, placeholder="Paste the article text here…")
            submitted = st.form_submit_button("Add pasted article")
        if submitted:
            try:
                article = article_from_text(body, title, url, published.isoformat() if published else "")
                st.session_state.articles[article.id] = article
                st.success(f"Added: {article.title}")
            except ValueError as exc:
                st.error(str(exc))
    with pdf_tab:
        uploads = st.file_uploader("Select text-based PDF files", type=["pdf"], accept_multiple_files=True)
        pdf_url = st.text_input("Optional source URL for PDFs", key="pdf_url")
        pdf_date = st.date_input("Optional publication date for PDFs", value=None, key="pdf_date")
        if st.button("Add selected PDFs"):
            for uploaded in uploads or []:
                try:
                    article = article_from_pdf(uploaded.getvalue(), uploaded.name, pdf_url,
                                               pdf_date.isoformat() if pdf_date else "")
                    st.session_state.articles[article.id] = article
                    st.success(f"Added: {article.title}")
                except ValueError as exc:
                    st.error(str(exc))

    pending = list(st.session_state.articles.values())
    if pending:
        st.markdown(f"**Ready to analyse:** {len(pending)} article(s)")
        if st.button("Analyse articles", type="primary"):
            if not store:
                st.error("The local vector store is unavailable.")
            else:
                try:
                    llm = get_llm()
                    progress = st.progress(0, text="Analysing articles…")
                    for i, article in enumerate(pending):
                        store.add_article(article)
                        if article.id not in st.session_state.analyses:
                            st.session_state.analyses[article.id] = llm.analyse(article)
                        analysis_repository.save(article, st.session_state.analyses[article.id])
                        progress.progress((i + 1) / len(pending), text=f"Analysed {i + 1} of {len(pending)}")
                    if indexed_article_metric is not None:
                        indexed_article_metric.metric("Indexed articles", len(store.articles()))
                    st.success("Analysis complete. Open Event intelligence or Ask the evidence.")
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

with events:
    st.subheader("Event overview")
    analysed = [article for article in st.session_state.articles.values() if article.id in st.session_state.analyses]
    if not analysed:
        if st.session_state.articles:
            st.info("Indexed articles were restored, but their earlier analyses were not saved. Open Add articles and select Analyse articles once to rebuild event intelligence.")
        else:
            st.caption("Analyse at least one article to see event intelligence.")
    else:
        try:
            encoder = store.encoder
            groups = cluster_articles(analysed, encoder)
            st.write(f"Found **{len(groups)} similarity group(s)** across {len(analysed)} analysed article(s).")
            llm = get_llm()
            for index, group in enumerate(groups, start=1):
                group_analyses = [st.session_state.analyses[item.id] for item in group]
                with st.expander(f"Event group {index}: {group_analyses[0].event_name} ({len(group)} source(s))", expanded=True):
                    for article, analysis in zip(group, group_analyses):
                        st.markdown(f"**{article.title}** — {analysis.summary}")
                        if article.url:
                            st.markdown(f"[Open source]({article.url})")
                        if analysis.entities:
                            st.write("Entities:", ", ".join(analysis.entities))
                        if analysis.claims:
                            st.markdown("Claims")
                            for claim in analysis.claims:
                                st.markdown(f"- {claim}")
                        if analysis.developments:
                            st.markdown("Developments")
                            for development in analysis.developments:
                                st.markdown(f"- {development}")
                    if len(group) > 1 and st.button("Generate consolidated briefing", key=f"brief-{index}"):
                        try:
                            briefing = build_briefing(group, group_analyses, llm)
                            st.markdown(f"### {briefing.title}")
                            st.write(briefing.summary)
                            for development in briefing.developments:
                                st.markdown(f"- {development}")
                        except Exception as exc:
                            st.error(f"Briefing failed: {exc}")
        except Exception as exc:
            st.error(f"Could not group articles: {exc}")

with ask:
    st.subheader("Ask a question about indexed reporting")
    question = st.text_input("Question", placeholder="What changed across these reports?")
    if st.button("Search and answer", type="primary") and question.strip():
        if not store or store.collection.count() == 0:
            st.warning("Add and analyse at least one article first.")
        else:
            try:
                with st.spinner("Retrieving passages and checking evidence…"):
                    hits = store.search(question, limit=5)
                    if not hits:
                        st.warning("No relevant passages were found, so there is not enough evidence to answer.")
                    else:
                        result = get_llm().answer(question, hits)
                        if result.evidence_sufficient:
                            st.markdown(result.answer)
                        else:
                            st.warning(result.answer or "The indexed passages do not provide enough evidence to answer.")
                        st.markdown("**Supporting evidence**")
                        for hit in hits:
                            metadata = hit["metadata"]
                            source = f"{metadata['title']} · {metadata.get('published_date') or 'date unknown'}"
                            if metadata.get("url"):
                                source = f"[{source}]({metadata['url']})"
                            cited = " · cited" if hit["id"] in result.citations else ""
                            with st.expander(f"{source}{cited}"):
                                st.write(hit["text"])
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")

st.divider()
st.caption("AI outputs can be incomplete or mistaken. Review each cited passage and its original source.")
