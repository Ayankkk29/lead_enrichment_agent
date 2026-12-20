"""Offline tests for search parsing: no network, no Tavily key."""
from lead_agent.search import LinkedInSearcher, company_label, parse_linkedin_title

RESULTS = [
    {"url": "https://www.linkedin.com/in/pcopplestone", "title": "Paul Copplestone - Co-founder & CEO - Supabase | LinkedIn",
     "content": "Paul Copplestone. Co-founder and CEO at Supabase."},
    {"url": "https://www.linkedin.com/in/antwilson", "title": "Ant Wilson - CTO and Co-founder - Supabase | LinkedIn",
     "content": "Ant Wilson, Supabase"},
    {"url": "https://www.linkedin.com/in/someone-else", "title": "Jane Roe - CEO - OtherCorp | LinkedIn",
     "content": "CEO at OtherCorp"},  # wrong company
    {"url": "https://www.linkedin.com/in/bob-intern", "title": "Bob Smith - Intern - Supabase | LinkedIn",
     "content": "Intern at Supabase"},  # not a leader
    {"url": "https://www.linkedin.com/in/zzz", "title": "Mary Major - CEO - Supabase | LinkedIn",
     "content": "Supabase"},  # slug does not match name
    {"url": "https://www.linkedin.com/company/supabase", "title": "Supabase | LinkedIn", "content": "Supabase"},
]


def test_company_label():
    assert company_label("supabase.com") == "supabase"
    assert company_label("www.vapi.ai") == "vapi"


def test_parse_title():
    assert parse_linkedin_title("Paul Copplestone - Co-founder & CEO - Supabase | LinkedIn") == (
        "Paul Copplestone", "Co-founder & CEO")


def test_parse_leaders_filters_wrong_company_non_leaders_and_mismatched_slugs():
    leaders = LinkedInSearcher.parse_leaders(RESULTS, "supabase")
    assert [m.name for m in leaders] == ["Paul Copplestone", "Ant Wilson"]
    assert leaders[0].linkedin_url == "https://www.linkedin.com/in/pcopplestone"
    assert leaders[0].role == "Co-founder & CEO"


def test_pick_profile_requires_name_match_in_slug():
    assert LinkedInSearcher.pick_profile(RESULTS, "Paul Copplestone") == "https://www.linkedin.com/in/pcopplestone"
    assert LinkedInSearcher.pick_profile(RESULTS, "Nobody Here") is None


def test_parse_leaders_when_title_is_just_the_url():
    """Tavily frequently returns the profile URL as the title; name/role must come from content."""
    results = [
        {"url": "https://www.linkedin.com/in/paulcopplestone", "title": "https://www.linkedin.com/in/paulcopplestone",
         "content": "Paul Copplestone - Co-Founder & CEO at Supabase. Building the Postgres development platform."},
        {"url": "https://www.linkedin.com/in/ant-wilson-46179937", "title": "",
         "content": "Ant Wilson. CTO and Co-founder at Supabase | LinkedIn. London"},
        {"url": "https://www.linkedin.com/in/jane-roe", "title": "https://www.linkedin.com/in/jane-roe",
         "content": "Jane Roe, CEO at OtherCorp. Formerly engineer at Supabase."},  # leader of another company
    ]
    out = LinkedInSearcher.parse_leaders(results, "supabase")
    assert [m.name for m in out] == ["Paul Copplestone", "Ant Wilson"]
    assert "CEO" in out[0].role and "Founder" in out[0].role.title()
    assert out[1].linkedin_url == "https://www.linkedin.com/in/ant-wilson-46179937"


def test_stray_words_after_name_are_dropped():
    results = [
        {"url": "https://www.linkedin.com/in/paulcopplestone", "title": "https://www.linkedin.com/in/paulcopplestone",
         "content": "Paul Copplestone Headline CEO at Supabase"},
        {"url": "https://www.linkedin.com/in/ant-wilson-46179937", "title": "",
         "content": "Ant Wilson Headline Co-Founder & CTO at Supabase | LinkedIn"},
    ]
    out = LinkedInSearcher.parse_leaders(results, "supabase")
    assert [m.name for m in out] == ["Paul Copplestone", "Ant Wilson"]