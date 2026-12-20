"""HTML -> compact markdown, plus deterministic extraction of emails / LinkedIn links.

Token strategy: raw HTML never reaches the LLM. We (1) harvest contact signals from
the FULL DOM first (footers and nav often hold them), (2) strip scripts/styles/SVGs/
nav/footer/cookie banners, (3) convert to markdown with links and images dropped,
(4) de-duplicate and truncate to a per-page character budget.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin, urlparse

from bs4 import BeautifulSoup
from markdownify import markdownify as to_markdown

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_JUNK_EMAIL_SUFFIX = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js", ".woff", ".woff2")
_JUNK_EMAIL_DOMAINS = (
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "example.com",
    "domain.com",
    "email.com",
    "yourcompany.com",
    "yourdomain.com",
)
_NOISE_TAGS = ["script", "style", "noscript", "svg", "iframe", "canvas", "template", "link", "meta", "head"]
_BOILERPLATE_TAGS = ["nav", "footer"]
_COOKIE_RE = re.compile(r"cookie|consent|gdpr|onetrust|cc-window|truste", re.I)


@dataclass
class CleanedPage:
    url: str
    title: str
    meta_description: str
    markdown: str
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    raw_chars: int = 0

    @property
    def clean_chars(self) -> int:
        return len(self.markdown)


def normalize_linkedin(url: str) -> str:
    """Canonical form: https://www.linkedin.com/in/slug  (no query, fragment or trailing slash)."""
    url = url.strip()
    if url.startswith("//"):
        url = "https:" + url
    if not url.startswith("http"):
        url = "https://" + url.lstrip("/")
    p = urlparse(url)
    path = unquote(p.path).rstrip("/")
    host = "www.linkedin.com"
    return f"https://{host}{path}"


def _valid_email(addr: str) -> bool:
    low = addr.lower()
    if low.endswith(_JUNK_EMAIL_SUFFIX):
        return False
    domain = low.rsplit("@", 1)[-1]
    return not any(domain == d or domain.endswith("." + d) for d in _JUNK_EMAIL_DOMAINS)


def _safe_decompose(el) -> None:
    if getattr(el, "decomposed", False):
        return
    el.decompose()


def clean_html(html: str, url: str, max_chars: int) -> CleanedPage:
    soup = BeautifulSoup(html, "html.parser")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    meta_description = (meta.get("content", "") if meta else "").strip()

    # -- 1. harvest contact signals from the full DOM ---------------------------------
    emails: set[str] = set()
    linkedin: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        low = href.lower()
        if low.startswith("mailto:"):
            addr = unquote(href[7:].split("?")[0])
            for e in EMAIL_RE.findall(addr):
                if _valid_email(e):
                    emails.add(e.lower())
                    # keep the address next to its label in the text the LLM sees
                    a.append(f" [email: {e.lower()}] ")
        elif "linkedin.com/" in low and ("/in/" in low or "/company/" in low):
            norm = normalize_linkedin(href)
            linkedin.add(norm)
            if "/in/" in low:
                # preserve the name <-> profile association inside team cards
                a.append(f" [LinkedIn: {norm}] ")

    for e in EMAIL_RE.findall(soup.get_text(" ")):
        if _valid_email(e):
            emails.add(e.lower())

    # -- 2. strip noise -----------------------------------------------------------------
    for el in soup.find_all(_NOISE_TAGS):
        _safe_decompose(el)
    for el in soup.find_all(_BOILERPLATE_TAGS):
        _safe_decompose(el)
    for el in soup.find_all(True):
        if getattr(el, "decomposed", False) or el.attrs is None:
            continue
        ident = " ".join(el.get("class", []) if isinstance(el.get("class"), list) else [str(el.get("class", ""))])
        ident += " " + str(el.get("id", ""))
        if _COOKIE_RE.search(ident) or el.get("role") in {"navigation", "contentinfo"}:
            _safe_decompose(el)

    # -- 3. markdown, then tidy -----------------------------------------------------------
    body = soup.body or soup
    text = to_markdown(str(body), heading_style="ATX", strip=["a", "img", "picture", "source", "button"])
    text = _tidy(text)
    text = _truncate(text, max_chars)

    return CleanedPage(
        url=url,
        title=title,
        meta_description=meta_description,
        markdown=text,
        emails=sorted(emails),
        linkedin_urls=sorted(linkedin),
        raw_chars=len(html),
    )


def _tidy(text: str) -> str:
    lines: list[str] = []
    prev = None
    for raw in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if line and not re.search(r"\w", line):  # lines of only punctuation / separators
            continue
        if line and line == prev:  # consecutive duplicates (carousels, repeated CTAs)
            continue
        lines.append(line)
        prev = line or prev
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = cut.rfind("\n")
    if boundary > max_chars * 0.6:
        cut = cut[:boundary]
    return cut.rstrip() + "\n[...truncated]"


def extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Return [(absolute_url, anchor_text)] for crawlable links on the page."""
    soup = BeautifulSoup(html, "html.parser")
    out: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        out.append((urljoin(base_url, href), a.get_text(" ", strip=True)[:80]))
    return out
