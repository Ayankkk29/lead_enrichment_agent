"""Find the subpages worth crawling (about / team / contact / pricing ...)."""
from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

# token -> weight. Tokens come from splitting the URL path on / - _
POSITIVE_TOKENS = {
    "about": 10,
    "team": 10,
    "leadership": 10,
    "founders": 9,
    "company": 9,
    "contact": 9,
    "management": 8,
    "executives": 8,
    "people": 7,
    "pricing": 5,
    "story": 4,
    "mission": 3,
    "customers": 2,
}
NEGATIVE_TOKENS = {
    "blog", "docs", "doc", "documentation", "changelog", "legal", "privacy", "terms", "login",
    "signin", "signup", "register", "cookie", "cookies", "status", "events", "news", "jobs",
    "careers", "support", "help", "community", "learn", "tutorials", "api", "download",
    "downloads", "podcast", "webinars", "press", "security", "partners", "case-studies",
}
COMMON_PATHS = ["/about", "/company", "/team", "/contact", "/pricing", "/about-us", "/contact-us"]
_ASSET_RE = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|css|js|json|xml|pdf|zip|mp4|mp3|woff2?|ttf)(\?.*)?$", re.I
)
_PAGINATION_QUERY_RE = re.compile(r"(?:^|&)(?:page|p|offset|cursor)=[^&]+", re.I)


def normalize_domain(raw: str) -> tuple[str, str]:
    """'https://www.Postman.com/x' -> ('postman.com', 'https://www.postman.com')."""
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("empty domain")
    if "://" not in raw:
        raw = "https://" + raw
    p = urlparse(raw)
    host = p.netloc.lower()
    if not host or "." not in host:
        raise ValueError(f"invalid domain: '{raw}'")
    domain = host[4:] if host.startswith("www.") else host
    return domain, f"{p.scheme or 'https'}://{host}"


def _bare_host(host: str) -> str:
    host = host.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _canonical(url: str) -> str:
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    query = p.query if _PAGINATION_QUERY_RE.search(p.query) else ""
    return urlunparse((p.scheme, p.netloc.lower(), path, "", query, ""))


def _score(path: str, anchor_text: str, query: str = "") -> int:
    tokens = [t for t in re.split(r"[/\-_]+", path.lower()) if t]
    score = sum(POSITIVE_TOKENS.get(t, 0) for t in tokens)
    if any(t in NEGATIVE_TOKENS for t in tokens):
        score -= 12
    depth = len([s for s in path.split("/") if s])
    score -= 2 * max(0, depth - 2)  # deep pages are usually articles, not company pages
    anchor = anchor_text.lower()
    if score > 0:  # anchor text only confirms a plausible path; it can't rescue a junk one
        for kw, w in POSITIVE_TOKENS.items():
            if re.search(rf"\b{kw}\b", anchor):
                score += w // 2
                break
    if _PAGINATION_QUERY_RE.search(query):
        score += 1
    return score


def discover_subpages(
    links: list[tuple[str, str]],
    home_url: str,
    max_pages: int,
    min_pages: int,
) -> list[str]:
    """Rank same-site links; top up with conventional paths when the site gave us few."""
    home = urlparse(home_url)
    home_host = _bare_host(home.netloc)
    home_canon = _canonical(home_url)

    best: dict[str, int] = {}
    for url, text in links:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or _bare_host(p.netloc) != home_host:
            continue
        if _ASSET_RE.search(p.path):
            continue
        canon = _canonical(url)
        if canon == home_canon or p.path in ("", "/"):
            continue
        s = _score(p.path, text, p.query)
        if s > 0 and s > best.get(canon, 0):
            best[canon] = s

    ranked = [u for u, _ in sorted(best.items(), key=lambda kv: (-kv[1], len(kv[0])))]
    selected = ranked[:max_pages]

    if len(selected) < min_pages:
        have = {urlparse(u).path.rstrip("/").lower() for u in selected}
        for path in COMMON_PATHS:
            if len(selected) >= min_pages:
                break
            if path not in have:
                selected.append(f"{home.scheme}://{home.netloc}{path}")
    return selected
