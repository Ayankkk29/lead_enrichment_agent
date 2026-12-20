"""Bonus: use the Tavily search API to (a) find missing LinkedIn URLs for known people and
(b) discover founders/executives that the website itself did not list.

Every search-derived fact is validated against the search result itself (company name must
appear, name must match the profile slug, a leadership keyword must be present), and callers
record the provenance in the result's warnings.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

import httpx

from .cleaner import normalize_linkedin
from .config import Settings
from .schemas import TeamMember

log = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
_PROFILE_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[^\s\"'<>?#]+", re.I)
_LEADER_RE = re.compile(
    r"\b(co-?founder|founder|ceo|chief executive|cto|chief technology|coo|chief operating|"
    r"cpo|chief product|cfo|chief financial|president)\b",
    re.I,
)
_NAME_RE = re.compile(r"^[A-Z][\w'’.\-]+(?:\s+[A-Z][\w'’.\-]+){1,3}$")
_TITLE_SPLIT_RE = re.compile(r"\s+[-–—|]\s+")


def company_label(domain: str) -> str:
    """'supabase.com' -> 'supabase', 'www.vapi.ai' -> 'vapi'."""
    host = domain.lower().removeprefix("www.")
    return host.split(".")[0]


def parse_linkedin_title(title: str) -> tuple[Optional[str], Optional[str]]:
    """'Paul Copplestone - Co-founder & CEO - Supabase | LinkedIn' -> ('Paul Copplestone', 'Co-founder & CEO')."""
    title = re.sub(r"\s*\|\s*LinkedIn\s*$", "", title.strip(), flags=re.I)
    parts = [p.strip() for p in _TITLE_SPLIT_RE.split(title) if p.strip()]
    if not parts:
        return None, None
    name = parts[0]
    role = parts[1] if len(parts) > 1 else None
    if role and _LEADER_RE.search(role) is None and len(parts) > 2:
        role = parts[1]
    return name, role


class LinkedInSearcher:
    def __init__(self, settings: Settings):
        self.s = settings
        self.enabled = settings.search_enabled

    # ------------------------------------------------------------------ transport
    async def _search(self, query: str, max_results: int = 8) -> list[dict]:
        """Raw Tavily call restricted to linkedin.com. Never raises; returns [] on any failure."""
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(
                    TAVILY_URL,
                    headers={"Authorization": f"Bearer {self.s.tavily_api_key}"},
                    json={"query": query, "max_results": max_results, "include_domains": ["linkedin.com"]},
                )
            if resp.status_code != 200:
                log.warning("Tavily HTTP %s for query '%s': %s", resp.status_code, query, resp.text[:120])
                return []
            results = resp.json().get("results", [])
            log.info("Tavily: %d result(s) for '%s'", len(results), query)
            return results
        except Exception as exc:
            log.warning("Tavily search failed for '%s': %s", query, exc)
            return []

    # ----------------------------------------------------------------- operations
    async def find_profile(self, name: str, role: Optional[str], company: str) -> Optional[str]:
        """Return a LinkedIn /in/ URL for a known person, or None."""
        if not self.enabled:
            return None
        query = f"{name} {role or ''} {company_label(company)} LinkedIn".replace("  ", " ").strip()
        results = await self._search(query, max_results=5)
        return self.pick_profile(results, name, company_label(company))

    @staticmethod
    def pick_profile(results: list[dict], name: str, label: Optional[str] = None) -> Optional[str]:
        """Pick the profile whose slug matches ``name`` (and, if ``label`` is given, whose
        search result mentions the company, so a same-named person elsewhere is not chosen)."""
        name_tokens = [t for t in re.split(r"\W+", name.lower()) if len(t) > 1]
        for r in results:
            m = _PROFILE_RE.search(r.get("url", ""))
            if not m:
                continue
            if label and label not in f"{r.get('title', '')} {r.get('content', '')[:400]}".lower():
                log.debug("pick_profile: skipped %s (company '%s' not in result)", r.get("url"), label)
                continue
            url = normalize_linkedin(m.group(0))
            slug = url.lower().rsplit("/in/", 1)[-1]
            # guard against wrong-person matches: slug must contain part of the name
            if any(t in slug for t in name_tokens):
                return url
        return None

    async def discover_leaders(self, domain: str, limit: int = 3) -> list[TeamMember]:
        """Find founders/executives of the company via LinkedIn search results."""
        if not self.enabled:
            return []
        label = company_label(domain)
        queries = [f"{label} co-founder CEO", f"{label} founder CTO"]
        found: dict[str, TeamMember] = {}
        for q in queries:
            if len(found) >= limit:
                break
            for member in self.parse_leaders(await self._search(q), label):
                found.setdefault(member.linkedin_url or member.name, member)
        return list(found.values())[:limit]

    @staticmethod
    def parse_leaders(results: list[dict], label: str) -> list[TeamMember]:
        """Turn LinkedIn search hits into TeamMembers, dropping anything that is not clearly
        a leader of THIS company.

        Tavily often returns the profile URL as the "title", so names and roles are read from
        the title when it is a real title, otherwise from the result text. A person is kept only if
        (1) the company name appears, (2) the name matches the profile URL slug, and
        (3) a founder/executive keyword sits right next to the company name."""
        out: list[TeamMember] = []
        for r in results:
            m = _PROFILE_RE.search(r.get("url", ""))
            if not m:
                continue
            url = normalize_linkedin(m.group(0))
            slug = re.sub(r"[^a-z]", "", url.lower().rsplit("/in/", 1)[-1])
            title = (r.get("title", "") or "").strip()
            title_is_url = (not title) or title.lower().startswith("http") or "linkedin.com/" in title.lower()
            content = (r.get("content", "") or "")[:700]
            blob = content if title_is_url else f"{title}. {content}"
            if label not in blob.lower():
                log.debug("discover: rejected %s (company not mentioned)", url)
                continue

            name, role = (None, None) if title_is_url else parse_linkedin_title(title)
            if not name or not _NAME_RE.match(name):
                name = _name_matching_slug(blob, slug, label)
            if not name:
                log.debug("discover: rejected %s (no name matching the profile URL)", url)
                continue
            if not any(t in slug for t in re.split(r"\W+", name.lower()) if len(t) > 2):
                log.debug("discover: rejected %s (name does not match slug)", url)
                continue

            window_role = _role_near_company(blob, label)
            if not window_role:
                log.debug("discover: rejected %s (no founder/exec keyword near '%s')", url, label)
                continue
            if not role or not _LEADER_RE.search(role):
                role = window_role
            out.append(TeamMember(name=name, role=role, linkedin_url=url))
        return out


_CAP_SEQ_RE = re.compile(r"[A-Z][^\W\d_]+(?:['’\-][^\W\d_]+)*(?:\s+[A-Z][^\W\d_]+(?:['’\-][^\W\d_]+)*){1,2}")


def _name_matching_slug(text: str, slug: str, label: str) -> Optional[str]:
    """First capitalised word sequence in ``text`` whose words appear in the profile slug."""
    for m in _CAP_SEQ_RE.finditer(text):
        words = [w for w in m.group(0).split()
                 if w.lower() not in {label, "linkedin"} and not _LEADER_RE.fullmatch(w)]
        if len(words) < 2:
            continue
        kept: list[str] = []
        for w in words:
            t = re.sub(r"[^a-z]", "", w.lower())
            if len(t) > 2 and t not in slug:
                break  # stray word such as "Headline" or a job title: the name ends here
            kept.append(w)
        if len(kept) >= 2 and any(len(re.sub(r"[^a-z]", "", w.lower())) > 2 for w in kept):
            return " ".join(kept)
    return None


def _role_near_company(text: str, label: str) -> Optional[str]:
    """Leadership keyword(s) in the same clause as the company name, e.g. 'Co-founder & CEO at Supabase'.
    The clause starts after the last sentence/field boundary before the company name, so
    'CEO at OtherCorp. Formerly engineer at Supabase' does not count."""
    low = text.lower()
    start = 0
    while (i := low.find(label, start)) != -1:
        before = text[:i]
        cut = max(before.rfind(". "), before.rfind("|"), before.rfind("\n"), before.rfind("; "))
        clause = before[cut + 1:][-120:]
        found: list[str] = []
        for km in _LEADER_RE.finditer(clause):
            kw = km.group(0)
            kw = kw.upper() if len(kw) <= 4 else kw.title()
            if kw not in found:
                found.append(kw)
        if found:
            return " & ".join(found)
        start = i + len(label)
    return None