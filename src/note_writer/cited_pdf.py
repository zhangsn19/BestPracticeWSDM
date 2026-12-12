"""Retrieve cited PDFs from configured publishers and read short, text-based documents."""

import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

import requests
from pypdf import PdfReader

MAX_BYTES = 32 * 1024 * 1024


def fetch_pdf(url, hosts, directory):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc not in hosts
        or parts.hostname != parts.netloc
    ):
        return "outside_hosts", None
    path = directory / (sha256(url.encode()).hexdigest() + ".pdf")
    if path.is_file():
        return "available", path
    try:
        with requests.get(
            url, stream=True, timeout=(6, 24), allow_redirects=False
        ) as response:
            if response.status_code != 200:
                return f"http_{response.status_code}", None
            with tempfile.NamedTemporaryFile(
                dir=directory, delete_on_close=False
            ) as tmp:
                for chunk in response.iter_content(65536):
                    if tmp.tell() + len(chunk) > MAX_BYTES:
                        return "over_size_limit", None
                    tmp.write(chunk)
                tmp.seek(0)
                if b"%PDF-" not in tmp.read(32):
                    return "not_pdf", None
                tmp.flush()
                os.link(tmp.name, path)
        return "available", path
    except FileExistsError:
        return "available", path
    except requests.RequestException:
        return "request_error", None


def short_pdf_record(url, hosts, *, diagnostics=None):
    document_url, fragment = urldefrag(url)
    page_reference = re.fullmatch(r"page=([1-9][0-9]{0,5})", fragment)
    with tempfile.TemporaryDirectory() as directory:
        status, path = fetch_pdf(document_url, hosts, Path(directory))
        if diagnostics is not None:
            diagnostics[url] = status if path is None else "page_extraction_failed"
        if path is None:
            return None
        with path.open("rb") as source:
            reader = PdfReader(source)
            if reader.is_encrypted:
                return None
            page_count = len(reader.pages)
            if page_reference:
                index = int(page_reference[1])
                if index > page_count:
                    return None
                selected = ((index, reader.pages[index - 1]),)
            else:
                if not 0 < page_count <= 12:
                    return None
                selected = enumerate(reader.pages, start=1)
            pages = []
            length = 0
            for index, page in selected:
                text = (page.extract_text(extraction_mode="layout" if page_reference else "plain") or "").strip()
                length += len(text)
                if not text or length > 24000:
                    return None
                pages.append({"page": index, "text": text})
    if diagnostics is not None:
        diagnostics[url] = "extracted"
    return {"url": url, "type": "cited PDF, extracted text by physical page", "pages": pages}
