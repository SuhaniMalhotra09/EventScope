"""Create normalized articles from pasted text and PDF uploads."""

import hashlib
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from src.models import Article
from src.preprocessing.text import clean_text


def article_id(text: str, url: str = "", title: str = "", published_date: str = "") -> str:
    """Return a stable key for this article version and source."""
    body = clean_text(text).lower()
    source = url.strip()
    if source:
        parsed_source = urlsplit(source)
        source = urlunsplit((parsed_source.scheme.lower(), parsed_source.netloc.lower(),
                             parsed_source.path, parsed_source.query, parsed_source.fragment))
    # Keep content or metadata revisions distinct so old chunks cannot mask them.
    identity = "\n".join((source, title.strip().lower(), published_date.strip(), body))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def article_from_text(text: str, title: str = "", url: str = "", published_date: str = "") -> Article:
    body = clean_text(text)
    if not body:
        raise ValueError("Article text is empty.")
    source_url = url.strip()
    if source_url:
        parsed_url = urlsplit(source_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("Source URL must be a valid http:// or https:// URL.")
    inferred_title = title.strip() or next((line.strip() for line in body.splitlines() if line.strip()), "Untitled article")[:180]
    published = published_date.strip()
    return Article(id=article_id(body, source_url, inferred_title, published), title=inferred_title,
                   text=body, url=source_url, published_date=published)


def article_from_pdf(data: bytes, filename: str, url: str = "", published_date: str = "") -> Article:
    """Extract readable text and basic metadata from a PDF byte stream."""
    try:
        import fitz

        with fitz.open(stream=data, filetype="pdf") as document:
            text = "\n".join(page.get_text() for page in document)
            pdf_title = (document.metadata or {}).get("title", "")
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{Path(filename).name}': {exc}") from exc
    if not clean_text(text):
        raise ValueError(f"PDF '{Path(filename).name}' has no extractable text. Scanned PDFs need OCR, which this MVP does not include.")
    article = article_from_text(text, title=pdf_title or Path(filename).stem, url=url, published_date=published_date)
    return article.model_copy(update={"source_type": "PDF upload"})
