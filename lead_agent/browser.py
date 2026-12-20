"""Page fetching: headless Chromium (Playwright) with a static-HTTP fallback.

Every public method returns a ``FetchResult`` and NEVER raises, so one bad page
can never take the pipeline down.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Optional

import httpx

from .config import Settings

log = logging.getLogger(__name__)

_BLOCKED_TITLE_MARKERS = (
    "just a moment",
    "attention required",
    "access denied",
    "are you a robot",
    "verify you are human",
    "security check",
    "request blocked",
)
_BLOCKED_BODY_MARKERS = (
    "enable javascript and cookies to continue",
    "checking your browser before accessing",
    "verify you are human",
    "unusual traffic from your computer",
    "cf-chl",
)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: Optional[int]
    html: str
    error: Optional[str] = None
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return (
            self.error is None
            and self.status is not None
            and self.status < 400
            and not self.blocked
            and bool(self.html)
        )

    def describe_failure(self) -> str:
        if self.ok:
            return ""
        if self.blocked:
            return f"blocked by bot protection (HTTP {self.status})"
        if self.error:
            return self.error
        if self.status == 404:
            return "404 not found"
        if self.status:
            return f"HTTP {self.status}"
        return "empty response"


def looks_blocked(status: Optional[int], html: str) -> bool:
    """Heuristic bot-wall / captcha detection."""
    if status in (401, 403, 429):
        return True
    if not html:
        return False
    m = _TITLE_RE.search(html[:5000])
    title = m.group(1).strip().lower() if m else ""
    if any(marker in title for marker in _BLOCKED_TITLE_MARKERS):
        return True
    # Challenge pages are tiny; real pages that merely embed a captcha script are not.
    if len(html) < 12_000:
        low = html.lower()
        return any(marker in low for marker in _BLOCKED_BODY_MARKERS)
    return False


class BrowserFetcher:
    """Async context manager owning one Chromium instance shared by all fetches."""

    def __init__(self, settings: Settings):
        self.s = settings
        self._pw = None
        self._browser = None
        self._context = None
        self._http: Optional[httpx.AsyncClient] = None
        self._sem = asyncio.Semaphore(settings.page_concurrency)

    @property
    def mode(self) -> str:
        return "playwright" if self._context else "static-http"

    async def __aenter__(self) -> "BrowserFetcher":
        self._http = httpx.AsyncClient(
            follow_redirects=True,
            timeout=self.s.page_timeout_ms / 1000,
            headers={"User-Agent": self.s.user_agent, "Accept-Language": "en-US,en;q=0.9"},
        )
        try:
            from playwright.async_api import async_playwright

            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True)
            self._context = await self._browser.new_context(
                user_agent=self.s.user_agent,
                viewport={"width": 1366, "height": 900},
                locale="en-US",
            )
            # Speed + bandwidth: we only need text, so skip images/media/fonts.
            await self._context.route("**/*", self._route_filter)
            log.info("Headless Chromium started")
        except Exception as exc:  # playwright missing, browsers not installed, sandbox issues...
            log.warning(
                "Playwright unavailable (%s: %s). Falling back to static HTTP fetching "
                "(JS-rendered content will be missed). Run `playwright install chromium`.",
                type(exc).__name__,
                str(exc)[:150],
            )
            await self._close_playwright()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._close_playwright()
        if self._http:
            await self._http.aclose()

    async def _close_playwright(self) -> None:
        for closer in (
            getattr(self._context, "close", None),
            getattr(self._browser, "close", None),
            getattr(self._pw, "stop", None),
        ):
            if closer:
                try:
                    await closer()
                except Exception:
                    pass
        self._context = self._browser = self._pw = None

    @staticmethod
    async def _route_filter(route) -> None:
        if route.request.resource_type in {"image", "media", "font"}:
            await route.abort()
        else:
            await route.continue_()

    # ------------------------------------------------------------------ public
    async def fetch(self, url: str) -> FetchResult:
        result = FetchResult(url, url, None, "", error="not attempted")
        for attempt in range(1, self.s.fetch_retries + 2):
            async with self._sem:
                try:
                    result = await (
                        self._fetch_browser(url) if self._context else self._fetch_static(url)
                    )
                except Exception as exc:  # defensive: never propagate
                    result = FetchResult(url, url, None, "", error=f"{type(exc).__name__}: {exc}"[:300])
            if result.ok or not self._retryable(result) or attempt > self.s.fetch_retries:
                break
            delay = 1.5 * attempt
            log.info("Retrying %s in %.1fs (%s)", url, delay, result.describe_failure())
            await asyncio.sleep(delay)
        return result

    @staticmethod
    def _retryable(r: FetchResult) -> bool:
        if r.blocked and r.status != 429:
            return False  # retrying a captcha wall just burns time
        return r.error is not None or r.status in _RETRYABLE_STATUS

    # ----------------------------------------------------------------- backends
    async def _fetch_browser(self, url: str) -> FetchResult:
        page = await self._context.new_page()
        try:
            try:
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=self.s.page_timeout_ms)
            except Exception as exc:
                return FetchResult(url, url, None, "", error=f"{type(exc).__name__}: {str(exc)[:200]}")

            # Let SPA frameworks hydrate; best-effort, never fatal.
            try:
                await page.wait_for_load_state("networkidle", timeout=self.s.network_idle_timeout_ms)
            except Exception:
                pass
            try:  # trigger lazy-loaded sections
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(600)
            except Exception:
                pass

            html = await page.content()
            status = resp.status if resp else 200
            return FetchResult(url, page.url, status, html, blocked=looks_blocked(status, html))
        finally:
            try:
                await page.close()
            except Exception:
                pass

    async def _fetch_static(self, url: str) -> FetchResult:
        try:
            resp = await self._http.get(url)
        except httpx.TimeoutException:
            return FetchResult(url, url, None, "", error="timeout")
        except httpx.HTTPError as exc:
            return FetchResult(url, url, None, "", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        ctype = resp.headers.get("content-type", "")
        if ctype and "html" not in ctype and "xml" not in ctype:
            return FetchResult(url, str(resp.url), resp.status_code, "", error=f"non-HTML content ({ctype})")
        html = resp.text
        return FetchResult(
            url, str(resp.url), resp.status_code, html, blocked=looks_blocked(resp.status_code, html)
        )
