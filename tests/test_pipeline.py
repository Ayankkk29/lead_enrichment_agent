"""Pipeline tests with a fake fetcher + fake LLM: no network, no API key."""
import asyncio
from dataclasses import replace

from lead_agent import pipeline
from lead_agent.browser import FetchResult, looks_blocked
from lead_agent.config import Settings
from lead_agent.extractor import LLMExtractor, Hints
from lead_agent.cleaner import clean_html
from lead_agent.pipeline import enrich_domain
from lead_agent.schemas import CompanyIntel, TeamMember

HOME = """<html><head><title>Acme</title></head><body>
<a href="/about">About</a><a href="/team">Team</a><a href="/contact">Contact</a><a href="/pricing">Pricing</a>
<h1>Acme builds APIs for developers</h1><p>%s</p></body></html>""" % ("Great product. " * 30)
ABOUT = "<html><body><h1>About Acme</h1><p>Founded by Jane Doe, CEO. %s</p></body></html>" % ("We care. " * 30)
TEAM = ('<html><body><h2>Team</h2><h3>Jane Doe</h3><p>CEO</p>'
        '<a href="https://linkedin.com/in/jane-doe">in</a><p>%s</p></body></html>' % ("Hello. " * 40))
CONTACT = '<html><body><h1>Contact</h1><a href="mailto:hello@acme.com">Mail</a><p>%s</p></body></html>' % ("Reach us. " * 30)


def settings() -> Settings:
    s = Settings.from_env()
    return replace(s, api_key="test", tavily_api_key="", fetch_retries=0)


class FakeFetcher:
    def __init__(self, pages: dict[str, FetchResult]):
        self.pages = pages

    async def fetch(self, url: str) -> FetchResult:
        return self.pages.get(url, FetchResult(url, url, 404, "<html>nope</html>"))


def ok(url, html):
    return FetchResult(url, url, 200, html)


class FakeExtractor:
    """Mimics LLMExtractor but returns a canned answer (incl. hallucinations) and runs real grounding."""

    def __init__(self, intel: CompanyIntel):
        self.intel = intel

    async def extract(self, domain, pages, hints, usage):
        usage.llm_calls += 1
        usage.input_tokens += 1000
        usage.output_tokens += 200
        return LLMExtractor._ground(self.intel, pages, hints)


class NoSearch:
    enabled = False


INTEL = CompanyIntel(
    company_overview="Acme builds APIs. They serve developers.",
    target_audience="Developers",
    contact_emails=["hello@acme.com", "invented@acme.com"],  # second one is hallucinated
    leadership=[
        TeamMember(name="Jane Doe", role="CEO", linkedin_url="https://www.linkedin.com/in/jane-doe"),
        TeamMember(name="Made Up Person", role="CTO", linkedin_url="https://www.linkedin.com/in/made-up"),
    ],
    data_confidence_score=0.95,
)


def run(coro):
    return asyncio.run(coro)


def test_happy_path_with_one_failing_subpage_and_grounding():
    f = FakeFetcher({
        "https://acme.com": ok("https://acme.com", HOME),
        "https://acme.com/about": ok("https://acme.com/about", ABOUT),
        "https://acme.com/team": ok("https://acme.com/team", TEAM),
        "https://acme.com/contact": ok("https://acme.com/contact", CONTACT),
        # /pricing -> 404 from FakeFetcher
    })
    r = run(enrich_domain("acme.com", f, FakeExtractor(INTEL), NoSearch(), settings()))
    assert r.status == "success"
    assert r.data.contact_emails == ["hello@acme.com"]  # hallucinated email dropped
    assert [m.name for m in r.data.leadership] == ["Jane Doe"]  # hallucinated person dropped
    assert r.data.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"
    assert any(p.error == "404 not found" for p in r.pages)
    assert any("subpage" in w for w in r.warnings)
    assert r.usage.input_tokens == 1000 and r.usage.estimated_cost_usd > 0


def test_unreachable_domain_does_not_crash():
    bad = FetchResult("https://dead.io", "https://dead.io", None, "", error="timeout")
    f = FakeFetcher({"https://dead.io": bad, "https://www.dead.io": bad})
    r = run(enrich_domain("dead.io", f, FakeExtractor(INTEL), NoSearch(), settings()))
    assert r.status == "failed" and r.data is None
    assert "timeout" in r.warnings[0]


def test_bot_blocked_homepage_is_reported():
    blocked = FetchResult("https://b.com", "https://b.com", 403, "<title>Just a moment...</title>", blocked=True)
    r = run(enrich_domain("b.com", FakeFetcher({"https://b.com": blocked}), FakeExtractor(INTEL), NoSearch(), settings()))
    assert r.status == "failed" and "bot protection" in r.warnings[0]


def test_llm_failure_degrades_to_partial_with_deterministic_data():
    from lead_agent.extractor import ExtractionError

    class Boom:
        async def extract(self, *a, **k):
            raise ExtractionError("rate limited")

    f = FakeFetcher({"https://acme.com": ok("https://acme.com", HOME),
                     "https://acme.com/contact": ok("https://acme.com/contact", CONTACT)})
    r = run(enrich_domain("acme.com", f, Boom(), NoSearch(), settings()))
    assert r.status == "partial" and r.data.contact_emails == ["hello@acme.com"]
    assert r.data.data_confidence_score <= 0.1


def test_second_pass_navigation_follows_link_from_successful_subpage():
    home = """<html><body>
<a href="/about">About</a><a href="/contact">Contact</a><a href="/pricing">Pricing</a>
<h1>Acme APIs</h1><p>%s</p></body></html>""" % ("Useful. " * 30)
    about = '<html><body><a href="/leadership">Leadership</a><h1>About Acme</h1><p>%s</p></body></html>' % ("About. " * 30)
    leadership = '<html><body><h1>Leadership</h1><p>Jane Doe, CEO. %s</p></body></html>' % ("Leader. " * 30)
    contact = '<html><body><h1>Contact</h1><p>%s</p></body></html>' % ("Hello. " * 30)

    f = FakeFetcher({
        "https://acme.com": ok("https://acme.com", home),
        "https://acme.com/about": ok("https://acme.com/about", about),
        "https://acme.com/contact": ok("https://acme.com/contact", contact),
        "https://acme.com/pricing": FetchResult(
            "https://acme.com/pricing", "https://acme.com/pricing", 404, "<html>nope</html>"
        ),
        "https://acme.com/leadership": ok("https://acme.com/leadership", leadership),
    })
    r = run(enrich_domain("acme.com", f, FakeExtractor(INTEL), NoSearch(), settings()))
    assert r.status == "success"
    assert any(p.url == "https://acme.com/leadership" and p.ok for p in r.pages)


def test_invalid_domain_input():
    r = run(enrich_domain("   ", FakeFetcher({}), FakeExtractor(INTEL), NoSearch(), settings()))
    assert r.status == "failed"


def test_block_detection():
    assert looks_blocked(403, "")
    assert looks_blocked(200, "<title>Attention Required! | Cloudflare</title>")
    assert not looks_blocked(200, "<title>Acme</title>" + "x" * 20000 + "captcha")


def test_schema_is_inlined_and_confidence_clamped():
    from lead_agent.extractor import TOOL_SCHEMA

    assert "$defs" not in str(TOOL_SCHEMA) and "$ref" not in str(TOOL_SCHEMA)
    assert CompanyIntel(company_overview="a", target_audience="b", data_confidence_score=85).data_confidence_score == 0.85
    assert CompanyIntel(company_overview="a", target_audience="b", data_confidence_score="x").data_confidence_score == 0.0


def test_run_pipeline_closes_llm_client(monkeypatch):
    class FakeExtractor:
        closed = False

        def __init__(self, settings):
            pass

        async def close(self):
            FakeExtractor.closed = True

    class FakeFetcher:
        mode = "static-http"

        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(pipeline, "LLMExtractor", FakeExtractor)
    monkeypatch.setattr(pipeline, "LinkedInSearcher", lambda settings: NoSearch())
    monkeypatch.setattr(pipeline, "BrowserFetcher", FakeFetcher)

    results, mode = run(pipeline.run_pipeline([], settings()))

    assert results == []
    assert mode == "static-http"
    assert FakeExtractor.closed
