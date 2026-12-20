# Autonomous Lead Enrichment Agent

Give it company domains; it crawls their public site with a headless browser, compresses the pages into token-efficient markdown, and uses an LLM with **strict structured output** to return:

| Field | Notes |
|---|---|
| `company_overview` | 2-sentence summary |
| `target_audience` | ICP, e.g. "Developers building backend applications" |
| `contact_emails` | generic/public emails (contact@, sales@, support@...) |
| `leadership` | name, role, LinkedIn URL (if discoverable) |
| `data_confidence_score` | 0.0-1.0 |

Plus per-domain **token usage and estimated cost**, per-page crawl status, and warnings.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium                            # one-time browser download

cp .env.example .env                                   # then edit .env and add your API key
python main.py                                         # runs postman.com, supabase.com, vapi.ai
```

Output is written to `output.json`. A verified run for the three assignment targets is
available in [`sample_output.json`](sample_output.json). Other ways to run:

```bash
python main.py stripe.com linear.app                   # any domains
python main.py --input domains.txt -o results.json     # one domain per line
python main.py --no-search -v                          # disable LinkedIn lookup, verbose logs
python -m pytest                                       # offline tests, no API key or network needed
```

### Environment variables (`.env`)

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `anthropic` (default) or `openai` (any OpenAI-compatible API: OpenAI, Groq, Together, Ollama) |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | key for the chosen provider |
| `LLM_MODEL` | optional; defaults to `claude-haiku-5-5` / `gpt-4o-mini` |
| `OPENAI_BASE_URL` | for Groq/Together/Ollama, e.g. `https://api.groq.com/openai/v1` |
| `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK` | USD per 1M tokens, used for cost tracking. **Defaults are placeholders; set your model's real prices.** |
| `TAVILY_API_KEY` | optional bonus: finds missing LinkedIn URLs via search |

Everything else (timeouts, page limits, concurrency) has a sensible default; see `.env.example`.

## How it works

```
domain -> homepage (Playwright) -> discover subpages -> fetch in parallel
       -> follow relevant links from successful pages (bounded second pass)
       -> clean to markdown (+ harvest emails/LinkedIn from full DOM)
       -> token budget -> LLM (forced tool call, Pydantic schema)
       -> grounding check -> optional LinkedIn search -> confidence adjust -> JSON
```

| Module | Responsibility |
|---|---|
| `lead_agent/browser.py` | Headless Chromium (images/fonts blocked, waits for network idle, scrolls for lazy content), retries with backoff, bot-wall detection, static-HTTP fallback |
| `lead_agent/discovery.py` | Scores same-site links by path tokens (`about`, `team`, `contact`, `pricing`...), preserves pagination URLs, penalises blog/docs/legal, and falls back to common paths |
| `lead_agent/cleaner.py` | HTML -> compact markdown; strips scripts/CSS/SVG/nav/footer/cookie banners; dedupes; truncates per page |
| `lead_agent/extractor.py` | Provider-agnostic LLM call with schema-forced tool use, Pydantic validation, retries, grounding |
| `lead_agent/search.py` | Bonus: Tavily lookup for missing LinkedIn profiles |
| `lead_agent/cost.py` | Token and cost accounting |
| `lead_agent/pipeline.py` | Orchestration, concurrency, graceful degradation, output writer |

### Design decisions

- **Token optimisation.** Raw HTML never reaches the model. Emails and LinkedIn links are harvested from the *full* DOM first (footers hold them), then boilerplate is stripped. LinkedIn links are inlined as `[LinkedIn: url]` next to the person's name so the name-to-profile association survives conversion. Hard caps: 8k chars/page, 30k chars/domain.
- **Bounded dynamic navigation.** After the initial subpage batch, the pipeline follows relevant links found on successful pages only while crawl slots remain. It does not recurse indefinitely.
- **Pagination-aware discovery.** Links with `page`, `p`, `offset`, or `cursor` query parameters remain distinct and can be crawled.
- **Reliable structured output.** The Pydantic model's JSON Schema is used as a forced tool call, then re-validated with Pydantic. A validator clamps the score to 0-1.
- **No hallucinated contacts.** After extraction, every email, person and LinkedIn URL is checked against the crawled text. Anything not literally present is dropped.
- **Honest confidence.** The LLM's self-estimate is capped when only the homepage was readable, reduced for failed pages, and capped when no contacts/leaders were found.
- **Prompt-injection hygiene.** The system prompt tells the model page content is data, not instructions.

### Resilience

| Failure | Behaviour |
|---|---|
| Timeout / network error / 429 / 5xx | retry with backoff, then recorded in `pages[].error` |
| 404 subpage | recorded, crawl continues |
| Bot wall / captcha / 403 | detected; not retried; homepage block marks domain `failed` with a clear reason |
| JS-only or empty page | rejected as "no usable content" |
| `domain` vs `www.domain` | tries the twin host if the first fails |
| Playwright unavailable | falls back to static HTTP with a warning |
| LLM error or invalid output | retries; if it still fails, returns `partial` with deterministic findings (emails, meta description) |
| Anything unexpected | caught per domain, so one site can never crash the run |

Result `status`: `success` (LLM ok and >=2 pages read), `partial`, or `failed`.

## Limitations / next steps

- Only same-host links are crawled (no subdomains); dynamic navigation is bounded to one follow-up pass.
- Sites that fully block automated browsers (strict Cloudflare/Datadome) are reported as blocked, not bypassed, by design.
- Leadership is only as good as the site's public pages; the Tavily bonus fills LinkedIn URLs but not missing people.
- Natural next steps: JSON-LD parsing, LangGraph/Browser-Use loop for dynamic navigation, response caching.
