from lead_agent.cleaner import clean_html, extract_links, normalize_linkedin
from lead_agent.discovery import discover_subpages, normalize_domain

HTML = """
<html><head><title>Acme - APIs</title>
<meta name="description" content="Acme builds payment APIs."><style>.x{color:red}</style></head>
<body>
<nav><a href="/about">About</a><a href="/blog">Blog</a></nav>
<div class="cookie-banner">We use cookies</div>
<h1>Payments for developers</h1><p>Ship faster.</p>
<svg><path d="M0"/></svg><script>var secret = 1;</script>
<div class="card"><h3>Jane Doe</h3><p>CEO</p>
<a href="https://www.linkedin.com/in/jane-doe/?utm=1"><svg></svg></a></div>
<footer>Contact <a href="mailto:Sales@acme.com?subject=hi">us</a> or support@acme.com
<img src="logo@2x.png"></footer>
</body></html>
"""


def test_clean_strips_noise_and_keeps_signal():
    page = clean_html(HTML, "https://acme.com", 5000)
    md = page.markdown
    assert "Payments for developers" in md
    assert "secret" not in md and "color:red" not in md
    assert "We use cookies" not in md
    assert "<svg" not in md and "<script" not in md
    # name <-> LinkedIn association preserved for the LLM
    assert "Jane Doe" in md and "[LinkedIn: https://www.linkedin.com/in/jane-doe]" in md
    assert page.meta_description == "Acme builds payment APIs."
    assert page.clean_chars < page.raw_chars


def test_contacts_harvested_from_footer_before_stripping():
    page = clean_html(HTML, "https://acme.com", 5000)
    assert page.emails == ["sales@acme.com", "support@acme.com"]  # logo@2x.png filtered
    assert page.linkedin_urls == ["https://www.linkedin.com/in/jane-doe"]


def test_truncation_budget():
    big = "<body>" + "<p>word </p>" * 5000 + "</body>"
    page = clean_html(big, "https://x.com", 1000)
    assert page.clean_chars <= 1020


def test_normalize_linkedin():
    assert normalize_linkedin("linkedin.com/in/john/?a=b#x") == "https://www.linkedin.com/in/john"


def test_normalize_domain():
    assert normalize_domain("https://www.Postman.com/x") == ("postman.com", "https://www.postman.com")
    assert normalize_domain("vapi.ai") == ("vapi.ai", "https://vapi.ai")


def test_discovery_ranks_company_pages_and_skips_junk():
    links = [
        ("https://acme.com/about", "About us"),
        ("https://acme.com/company/team", "Team"),
        ("https://acme.com/blog/about-our-new-feature", "Blog"),
        ("https://acme.com/docs/contact-api", "Docs"),
        ("https://acme.com/pricing", "Pricing"),
        ("https://other.com/about", "External"),
        ("https://acme.com/logo.png", ""),
        ("https://acme.com/", "Home"),
        ("https://acme.com/about#x", "About again"),
    ]
    out = discover_subpages(links, "https://acme.com", max_pages=5, min_pages=1)
    assert "https://acme.com/about" in out and "https://acme.com/company/team" in out
    assert "https://acme.com/pricing" in out
    assert not any("blog" in u or "docs" in u or "other.com" in u or ".png" in u for u in out)
    assert len(out) == len(set(out))


def test_discovery_falls_back_to_common_paths():
    out = discover_subpages([], "https://acme.com", max_pages=5, min_pages=3)
    assert out == ["https://acme.com/about", "https://acme.com/company", "https://acme.com/team"]


def test_discovery_keeps_distinct_pagination_urls():
    links = [
        ("https://acme.com/customers?page=2", "Next"),
        ("https://acme.com/customers?page=3", "Next"),
    ]
    out = discover_subpages(links, "https://acme.com", max_pages=5, min_pages=0)
    assert "https://acme.com/customers?page=2" in out
    assert "https://acme.com/customers?page=3" in out


def test_extract_links_resolves_relative():
    links = extract_links('<a href="/about">About</a><a href="mailto:a@b.co">m</a><a href="#top">t</a>', "https://acme.com/x")
    assert links == [("https://acme.com/about", "About")]
