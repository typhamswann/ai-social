"""
Extract company NAMES from JS-rendered VC portfolio pages via Playwright.

Most major VCs (a16z, Sequoia, FF, Bessemer, Lux, Lightspeed, etc.)
deliberately don't link out to portfolio companies but do display their
names in the rendered DOM. This module pulls those names with multi-pass
heuristics + Playwright DOM evaluation, deduplicates, and writes the list
to disk.

Output: data/eval/vc_portfolio_names_<firm>.json
        data/eval/vc_portfolio_names_combined.json

The combined file is the input to the URL resolver
(world_context.discovery._url_resolver.resolve_names) and ultimately the
blog discovery pipeline.

Run:
  python -m world_context.discovery.vc_name_extractor
"""
from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from pathlib import Path

from playwright.async_api import async_playwright


# Each entry: (firm_name, portfolio_url, name_extraction_hint)
# The hint is a comma-separated list of selectors to try for company names.
VC_TARGETS: list[tuple[str, str]] = [
    ("a16z",                "https://a16z.com/portfolio/"),
    ("a16z_invest_list",    "https://a16z.com/investment-list/"),
    ("sequoia",             "https://www.sequoiacap.com/our-companies/"),
    ("founders_fund",       "https://foundersfund.com/portfolio/"),
    ("benchmark",           "https://www.benchmark.com/companies"),
    ("greylock",            "https://greylock.com/portfolio/"),
    ("khosla",              "https://www.khoslaventures.com/portfolio/"),
    ("index_ventures",      "https://www.indexventures.com/companies"),
    ("general_catalyst",    "https://www.generalcatalyst.com/portfolio/"),
    ("lux_capital",         "https://www.lux.capital/companies"),
    ("ivp",                 "https://www.ivp.com/portfolio/"),
    ("usv",                 "https://www.usv.com/portfolio/"),
    ("accel",               "https://www.accel.com/portfolio"),
    ("gv",                  "https://www.gv.com/portfolio/"),
    ("crv",                 "https://www.crv.com/portfolio/"),
    ("kpcb",                "https://www.kpcb.com/companies"),
    ("felicis",             "https://www.felicis.com/portfolio"),
    ("battery",             "https://www.battery.com/portfolio/"),
    ("founders_club",       "https://www.foundersclub.com/portfolio"),
    ("conviction",          "https://www.conviction.com/portfolio"),
    ("lightspeed",          "https://lsvp.com/portfolio/"),  # alt URL
    ("bessemer",            "https://www.bessemerventures.com/portfolio"),
]


# Words that mean a candidate is junk (nav / footer / category / button text)
JUNK_NAMES = {
    "load more", "show more", "view all", "see all", "all", "filter", "filters",
    "category", "categories", "industry", "industries", "stage", "stages",
    "sort", "sort by", "by name", "by date", "recent", "alphabetical",
    "menu", "search", "close", "open", "next", "previous", "back",
    "home", "about", "contact", "team", "careers", "jobs", "blog",
    "portfolio", "investments", "investment", "companies", "company",
    "people", "founders", "partners", "press", "news", "events",
    "sign in", "sign up", "log in", "login", "subscribe",
    "twitter", "linkedin", "facebook", "instagram", "youtube", "github",
    "andreessen", "horowitz", "sequoia", "benchmark", "lightspeed",
    "founders fund", "khosla", "greylock", "felicis", "ivp", "usv", "accel",
    "google ventures", "kpcb", "kleiner perkins", "bessemer", "lux",
    "general catalyst", "battery", "founders club", "crv", "conviction",
    "index ventures", "index", "main", "footer", "header", "nav",
    "cookie", "cookies", "privacy", "terms", "legal", "accept",
    "yes", "no", "ok", "cancel", "submit", "send", "view", "read", "more",
    "english", "share", "click", "done", "save", "edit", "remove", "delete",
    "explore", "discover", "learn", "apply", "join", "follow",
    "newsletter", "topics", "topic", "articles", "podcasts", "videos",
    "go", "search...", "search ...", "search…",
    "filter by", "by category", "by industry", "by stage", "by year",
    "founder", "ceo", "cto", "operating partner", "venture partner",
    "general partner", "managing partner", "principal", "associate",
}


def _looks_like_company_name(text: str) -> bool:
    """Heuristic: is this a plausible company name (vs junk UI text)?"""
    if not text:
        return False
    t = text.strip()
    if len(t) < 2 or len(t) > 60:
        return False
    if t.lower() in JUNK_NAMES:
        return False
    if any(t.lower().startswith(p) for p in ("by ", "from ", "the ", "see ", "view ")):
        return False
    # Must have at least one letter
    if not re.search(r"[A-Za-z]", t):
        return False
    # Reject all lowercase phrases of 3+ words (likely sentences)
    words = t.split()
    if len(words) >= 4 and t == t.lower():
        return False
    # Reject anything that looks like a date or version
    if re.match(r"^\d{4}$", t) or re.match(r"^v?\d+\.\d+", t):
        return False
    # Reject email / URL shapes
    if "@" in t or "://" in t or t.startswith("http"):
        return False
    return True


async def _scroll_and_load(page, max_scrolls: int = 12, max_load_more_clicks: int = 30):
    """Scroll the page + click any 'load more' / 'show all' buttons to
    surface as many companies as possible."""
    # Try to dismiss cookie / consent banners
    for sel in ['button:has-text("Accept")', 'button:has-text("Allow")',
                'button:has-text("OK")', 'button:has-text("Got it")',
                'button:has-text("I agree")', 'button[aria-label*="accept" i]']:
        try:
            await page.click(sel, timeout=1500)
            break
        except Exception:
            pass

    # Repeated scroll
    for _ in range(max_scrolls):
        await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
        await page.wait_for_timeout(700)

    # Repeated load-more clicks
    for _ in range(max_load_more_clicks):
        clicked = False
        for sel in ['button:has-text("Load more")', 'button:has-text("Show more")',
                    'button:has-text("View all")', 'button:has-text("See all")',
                    'button:has-text("Show all")', 'a:has-text("Load more")',
                    'button[aria-label*="load more" i]', 'button[aria-label*="more"]']:
            try:
                btn = await page.query_selector(sel)
                if btn and await btn.is_visible():
                    await btn.click()
                    await page.wait_for_timeout(1200)
                    clicked = True
                    break
            except Exception:
                continue
        if not clicked:
            break


async def extract_names_from_page(page) -> set[str]:
    """Multi-strategy name extraction from the rendered page."""
    names: set[str] = set()

    # Strategy 1: any heading inside an article/card-shaped container
    via_cards = await page.evaluate("""() => {
        const out = new Set();
        const containers = document.querySelectorAll(
            'article, [class*="portfolio-item"], [class*="company-card"], '+
            '[class*="company-tile"], [class*="card"], [class*="grid-item"], '+
            '[class*="portfolio"], [class*="company"], li[class*="company"], '+
            'li[class*="portfolio"], li[class*="grid"]'
        );
        containers.forEach(el => {
            const heading = el.querySelector('h1, h2, h3, h4, h5, .name, .title, [class*="title"], [class*="name"]');
            if (heading) {
                const t = heading.textContent.trim();
                if (t) out.add(t);
            }
            // Image alt
            const img = el.querySelector('img[alt]');
            if (img && img.alt) out.add(img.alt.trim());
        });
        return Array.from(out);
    }""")
    for n in via_cards:
        if _looks_like_company_name(n):
            names.add(n)

    # Strategy 2: image alt text in any portfolio container
    via_alt = await page.evaluate("""() => {
        const out = new Set();
        document.querySelectorAll('img[alt]').forEach(img => {
            const alt = img.alt.trim();
            if (alt && alt.length < 60) out.add(alt);
        });
        return Array.from(out);
    }""")
    for n in via_alt:
        # Strip common suffixes like " logo"
        clean = re.sub(r"\s+(logo|icon|image|company|inc\.?|llc)$", "", n, flags=re.IGNORECASE).strip()
        if _looks_like_company_name(clean):
            names.add(clean)

    # Strategy 3: anchor text within portfolio sections
    via_anchors = await page.evaluate("""() => {
        const out = new Set();
        document.querySelectorAll(
            '[class*="portfolio"] a, [class*="company"] a, [class*="grid"] a, .companies a'
        ).forEach(a => {
            const t = a.textContent.trim();
            if (t) out.add(t);
        });
        return Array.from(out);
    }""")
    for n in via_anchors:
        if _looks_like_company_name(n):
            names.add(n)

    # Strategy 4: extract from JSON-shaped patterns in the rendered HTML
    html = await page.content()
    for m in re.finditer(r'"name"\s*:\s*"([^"]+)"', html):
        n = m.group(1)
        if _looks_like_company_name(n):
            names.add(n)

    return names


async def extract_one_vc(p, firm: str, url: str) -> dict:
    out = {"firm": firm, "url": url, "names": [], "error": None}
    try:
        ctx = await p.new_context()
        page = await ctx.new_page()
        try:
            await page.goto(url, wait_until="networkidle", timeout=35000)
        except Exception:
            try:
                # Some sites take longer; try with domcontentloaded
                await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            except Exception as e:
                out["error"] = f"goto: {type(e).__name__}: {str(e)[:100]}"
                await ctx.close()
                return out

        await _scroll_and_load(page)
        names = await extract_names_from_page(page)
        out["names"] = sorted(names)
        await ctx.close()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


async def main_async(targets: list[tuple[str, str]], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_names: dict[str, set[str]] = defaultdict(set)
    per_firm = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for firm, url in targets:
            print(f"  ► {firm}: {url}")
            r = await extract_one_vc(browser, firm, url)
            n = len(r["names"])
            print(f"     extracted {n} names" + (f" (err: {r['error']})" if r["error"] else ""))
            per_firm[firm] = r
            for name in r["names"]:
                all_names[name].add(firm)
            (output_dir / f"vc_portfolio_names_{firm}.json").write_text(json.dumps(r, indent=2))
        await browser.close()

    # Combined: name → list of firms that listed it
    combined = {n: sorted(firms) for n, firms in sorted(all_names.items())}
    (output_dir / "vc_portfolio_names_combined.json").write_text(
        json.dumps(combined, indent=2)
    )
    return {"per_firm": per_firm, "combined": combined}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="data/eval")
    ap.add_argument("--firm-prefix", default=None,
                    help="Only run firms whose key starts with this (debug)")
    args = ap.parse_args()

    targets = VC_TARGETS
    if args.firm_prefix:
        targets = [t for t in targets if t[0].startswith(args.firm_prefix)]

    print(f"Extracting names from {len(targets)} VC portfolios via Playwright…")
    out = asyncio.run(main_async(targets, Path(args.output_dir)))

    n_total = len(out["combined"])
    print(f"\nTotal unique company names across all VCs: {n_total}")
    print("\nPer-firm:")
    for firm, r in out["per_firm"].items():
        n = len(r["names"])
        print(f"  {firm:<25} {n:>5} names" + (f"  (err: {r['error'][:40]})" if r["error"] else ""))


if __name__ == "__main__":
    main()
