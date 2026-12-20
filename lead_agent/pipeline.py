"""Orchestration: domain -> crawl -> clean -> LLM -> grounded, scored result."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .browser import BrowserFetcher, FetchResult
from .cleaner import CleanedPage, clean_html, extract_links
from .config import Settings
from .cost import estimate_cost
from .discovery import discover_subpages, normalize_domain
from .extractor import ExtractionError, Hints, LLMExtractor
from .schemas import CompanyIntel, DomainResult, PageInfo, UsageStats
from .search import LinkedInSearcher

log = logging.getLogger(__name__)


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...


def _page_info(r: FetchResult, clean_chars: int = 0, note: str | None = None) -> PageInfo:
    return PageInfo(
        url=r.final_url or r.url,
        http_status=r.status,
        ok=r.ok and note is None,
        clean_chars=clean_chars,
        error=note or (None if r.ok else r.describe_failure()),
    )


def _alt_url(base_url: str) -> str:
    scheme, rest = base_url.split("://", 1)
    return f"{scheme}://{rest[4:]}" if rest.startswith("www.") else f"{scheme}://www.{rest}"


async def _fetch_homepage(fetcher: Fetcher, base_url: str) -> FetchResult:
    """Try the given host, then the www/non-www twin, then plain http (some tiny sites lack TLS)."""
    first = await fetcher.fetch(base_url)
    if first.ok:
        return first
    if first.status == 404 or first.blocked:
        return first  # the twin host will not fix a 404 or a bot wall
    second = await fetcher.fetch(_alt_url(base_url))
    return second if second.ok else first


def _fit_budget(pages: list[CleanedPage], max_total: int) -> list[CleanedPage]:
    """Homepage first; later pages are trimmed so the whole prompt stays under budget."""
    out, used = [], 0
    for p in pages:
        room = max_total - used
        if room < 500:
            break
        if p.clean_chars > room:
            p = CleanedPage(**{**p.__dict__, "markdown": p.markdown[:room].rstrip() + "\n[...truncated]"})
        out.append(p)
        used += p.clean_chars
    return out


def _adjust_confidence(intel: CompanyIntel, pages_ok: int, failed_pages: int) -> float:
    """Blend the LLM's self-estimate with objective evidence quality."""
    score = intel.data_confidence_score
    if pages_ok <= 1:
        score = min(score, 0.6)  # only the homepage: we have not seen about/team/contact
    if failed_pages:
        score -= min(0.1, 0.03 * failed_pages)
    if not intel.contact_emails and not intel.leadership:
        score = min(score, 0.7)
    return round(max(0.0, min(1.0, score)), 2)


async def enrich_domain(
    raw_domain: str,
    fetcher: Fetcher,
    extractor: LLMExtractor,
    searcher: LinkedInSearcher,
    settings: Settings,
) -> DomainResult:
    """Never raises: every failure mode is converted into a ``DomainResult``."""
    t0 = time.monotonic()
    try:
        domain, base_url = normalize_domain(raw_domain)
    except ValueError as exc:
        return DomainResult(domain=str(raw_domain), status="failed", warnings=[str(exc)])

    result = DomainResult(domain=domain, status="failed")
    try:
        await _enrich(domain, base_url, fetcher, extractor, searcher, settings, result)
    except Exception as exc:  # last-resort guard so gather() never loses other domains
        log.exception("[%s] unexpected error", domain)
        result.status = "failed"
        result.warnings.append(f"unexpected error: {type(exc).__name__}: {exc}"[:300])
    result.usage.estimated_cost_usd = estimate_cost(
        settings, result.usage.input_tokens, result.usage.output_tokens
    )
    result.elapsed_seconds = round(time.monotonic() - t0, 2)
    return result


async def _enrich(domain, base_url, fetcher, extractor, searcher, settings, result: DomainResult) -> None:
    # ---- Step 1a: homepage -------------------------------------------------------------
    home = await _fetch_homepage(fetcher, base_url)
    if not home.ok:
        result.pages.append(_page_info(home))
        result.warnings.append(f"homepage unreachable: {home.describe_failure()}")
        return
    home_clean = clean_html(home.html, home.final_url, settings.max_chars_per_page)
    result.pages.append(_page_info(home, home_clean.clean_chars))
    log.info("[%s] homepage ok: %d raw chars -> %d clean chars", domain, home_clean.raw_chars, home_clean.clean_chars)

    # ---- Step 1b: discover + fetch subpages ------------------------------------------------
    links = extract_links(home.html, home.final_url)
    targets = discover_subpages(links, home.final_url, settings.max_subpages, settings.min_pages_target)
    log.info("[%s] subpages: %s", domain, [t.split("//", 1)[-1] for t in targets])
    cleaned: list[CleanedPage] = [home_clean]
    failed_pages = 0
    seen_urls = {home.final_url.rstrip("/")}
    attempted_urls = {u.rstrip("/") for u in targets}

    async def fetch_targets(urls: list[str]) -> tuple[int, list[FetchResult]]:
        nonlocal failed_pages
        fetched = await asyncio.gather(*(fetcher.fetch(u) for u in urls), return_exceptions=True)
        successful: list[FetchResult] = []
        for url, r in zip(urls, fetched):
            if isinstance(r, BaseException):
                r = FetchResult(url, url, None, "", error=f"{type(r).__name__}: {r}"[:200])
            if r.ok and (r.final_url or r.url).rstrip("/") in seen_urls:
                continue
            if not r.ok:
                failed_pages += 1
                result.pages.append(_page_info(r))
                continue
            seen_urls.add((r.final_url or r.url).rstrip("/"))
            page = clean_html(r.html, r.final_url, settings.max_chars_per_page)
            if page.clean_chars < settings.min_useful_chars:
                failed_pages += 1
                result.pages.append(_page_info(r, page.clean_chars, note="no usable content (empty or JS-only)"))
                continue
            cleaned.append(page)
            successful.append(r)
            result.pages.append(_page_info(r, page.clean_chars))
        return failed_pages, successful

    _, successful = await fetch_targets(targets)

    # A bounded second pass follows relevant links found on successful subpages.
    # It fills unused crawl slots, so 404s or thin pages do not waste the budget.
    subpages_read = len(cleaned) - 1
    remaining = settings.max_subpages - subpages_read
    if remaining > 0 and successful:
        links = [
            link
            for r in successful
            for link in extract_links(r.html, r.final_url)
        ]
        extra = discover_subpages(links, home.final_url, remaining, 0)
        extra = [u for u in extra if u.rstrip("/") not in attempted_urls]
        if extra:
            attempted_urls.update(u.rstrip("/") for u in extra)
            log.info("[%s] second-pass navigation: %s", domain, [u.split("//", 1)[-1] for u in extra])
            await fetch_targets(extra)

    pages_ok = len(cleaned)
    if failed_pages:
        result.warnings.append(f"{failed_pages} subpage(s) could not be used")

    # ---- Step 2: token-budgeted context ----------------------------------------------------
    used = _fit_budget(cleaned, settings.max_total_chars)
    hints = Hints(
        emails=sorted({e for p in cleaned for e in p.emails}),
        linkedin_urls=sorted({u for p in cleaned for u in p.linkedin_urls}),
    )

    # ---- Step 3: LLM extraction ---------------------------------------------------------------
    try:
        intel = await extractor.extract(domain, used, hints, result.usage)
        llm_ok = True
    except ExtractionError as exc:
        llm_ok = False
        result.warnings.append(str(exc)[:300])
        # degrade gracefully: keep the deterministic findings instead of discarding the crawl
        intel = CompanyIntel(
            company_overview=home_clean.meta_description or "Unavailable: LLM extraction failed.",
            target_audience="Unknown",
            contact_emails=hints.emails[:5],
            leadership=[],
            data_confidence_score=0.1,
        )

    # ---- Bonus: LinkedIn lookup for leaders with no URL on the site ------------------------------
    if llm_ok and searcher.enabled:
        lookups = 0
        filled = 0
        for member in intel.leadership:
            if member.linkedin_url or lookups >= settings.max_search_lookups:
                continue
            lookups += 1
            member.linkedin_url = await searcher.find_profile(member.name, member.role, domain)
            filled += 1 if member.linkedin_url else 0
        if filled:
            result.warnings.append(f"{filled} LinkedIn URL(s) found via search (not on the website)")

        # Thin leadership on the site (e.g. Supabase): discover founders through search.
        if len(intel.leadership) < 2:
            existing_urls = {m.linkedin_url for m in intel.leadership if m.linkedin_url}
            existing_names = {t for m in intel.leadership for t in m.name.lower().split()}
            added = 0
            for cand in await searcher.discover_leaders(domain):
                tokens = set(cand.name.lower().split())
                if cand.linkedin_url in existing_urls or len(tokens & existing_names) >= 2:
                    continue
                intel.leadership.append(cand)
                added += 1
            if added:
                result.warnings.append(
                    f"{added} leader(s) discovered via LinkedIn search (not listed on the website)"
                )

    _normalize_text(intel)
    intel.data_confidence_score = (
        _adjust(intel, pages_ok, failed_pages) if llm_ok else intel.data_confidence_score
    )
    result.data = intel
    result.status = "success" if (llm_ok and pages_ok >= 2) else "partial"


_TYPOGRAPHIC = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u00a0": " "})


def _normalize_text(intel: CompanyIntel) -> None:
    """Replace non-breaking hyphens / spaces copied from web pages with plain ASCII ones."""
    intel.company_overview = intel.company_overview.translate(_TYPOGRAPHIC)
    intel.target_audience = intel.target_audience.translate(_TYPOGRAPHIC)
    for m in intel.leadership:
        m.name = m.name.translate(_TYPOGRAPHIC)
        if m.role:
            m.role = m.role.translate(_TYPOGRAPHIC)


def _adjust(intel: CompanyIntel, pages_ok: int, failed_pages: int) -> float:
    return _adjust_confidence(intel, pages_ok, failed_pages)


async def run_pipeline(domains: list[str], settings: Settings) -> tuple[list[DomainResult], str]:
    """Process all domains; returns (results in input order, fetch mode used)."""
    extractor = LLMExtractor(settings)
    searcher = LinkedInSearcher(settings)
    sem = asyncio.Semaphore(settings.domain_concurrency)

    try:
        async with BrowserFetcher(settings) as fetcher:

            async def guarded(d: str) -> DomainResult:
                async with sem:
                    log.info("=== %s ===", d)
                    return await enrich_domain(d, fetcher, extractor, searcher, settings)

            results = await asyncio.gather(*(guarded(d) for d in domains))
            return list(results), fetcher.mode
    finally:
        try:
            await extractor.close()
        except Exception as exc:
            log.warning("Failed to close LLM client: %s", exc)


def write_output(results: list[DomainResult], settings: Settings, path: str | Path, fetch_mode: str) -> dict:
    total = UsageStats(
        llm_calls=sum(r.usage.llm_calls for r in results),
        input_tokens=sum(r.usage.input_tokens for r in results),
        output_tokens=sum(r.usage.output_tokens for r in results),
    )
    total.estimated_cost_usd = round(sum(r.usage.estimated_cost_usd for r in results), 6)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm": {"provider": settings.provider, "model": settings.model},
        "fetch_mode": fetch_mode,
        "pricing_usd_per_mtok": {"input": settings.price_in_per_mtok, "output": settings.price_out_per_mtok},
        "totals": total.model_dump(),
        "results": [r.model_dump() for r in results],
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload