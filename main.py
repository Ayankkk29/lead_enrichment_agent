"""CLI entry point.

    python main.py                                  # runs the 3 assignment targets
    python main.py stripe.com linear.app            # any domains
    python main.py --input domains.txt -o out.json  # one domain per line
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from lead_agent.config import ConfigError, Settings
from lead_agent.pipeline import run_pipeline, write_output

DEFAULT_TARGETS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous lead enrichment agent")
    p.add_argument("domains", nargs="*", help="company domains (default: the 3 assignment targets)")
    p.add_argument("-i", "--input", help="text file with one domain per line")
    p.add_argument("-o", "--output", default="output.json", help="output JSON path (default: output.json)")
    p.add_argument("--no-search", action="store_true", help="disable the Tavily LinkedIn lookup bonus")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p.parse_args()


def load_domains(args: argparse.Namespace) -> list[str]:
    domains = list(args.domains)
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            domains += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    seen: set[str] = set()
    unique = [d for d in domains if not (d.lower() in seen or seen.add(d.lower()))]
    return unique or DEFAULT_TARGETS


def print_summary(payload: dict) -> None:
    print("\n" + "=" * 78)
    print(f"{'domain':<18}{'status':<10}{'conf':<7}{'pages':<8}{'tokens in/out':<16}{'cost USD':<10}{'time':>6}")
    print("-" * 78)
    for r in payload["results"]:
        conf = f"{r['data']['data_confidence_score']:.2f}" if r["data"] else "-"
        ok = sum(1 for p in r["pages"] if p["ok"])
        u = r["usage"]
        print(
            f"{r['domain']:<18}{r['status']:<10}{conf:<7}{ok}/{len(r['pages']):<6}"
            f"{u['input_tokens']}/{u['output_tokens']:<10}{u['estimated_cost_usd']:<10.5f}{r['elapsed_seconds']:>5.1f}s"
        )
        for w in r["warnings"]:
            print(f"    ! {w}")
    t = payload["totals"]
    print("-" * 78)
    print(f"TOTAL  llm_calls={t['llm_calls']}  tokens={t['input_tokens']}/{t['output_tokens']}  "
          f"est. cost=${t['estimated_cost_usd']:.5f}  (fetch mode: {payload['fetch_mode']})")


async def amain() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        settings = Settings.from_env()
        settings.validate()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    if args.no_search:
        settings = Settings(**{**settings.__dict__, "tavily_api_key": ""})

    domains = load_domains(args)
    logging.info("Enriching %d domain(s) with %s/%s (LinkedIn search: %s)",
                 len(domains), settings.provider, settings.model, "on" if settings.search_enabled else "off")

    results, mode = await run_pipeline(domains, settings)
    payload = write_output(results, settings, args.output, mode)
    print_summary(payload)
    print(f"\nWrote {args.output}")
    return 0 if any(r.status != "failed" for r in results) else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
