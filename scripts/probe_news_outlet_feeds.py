"""
Probe candidate news-outlet RSS feeds — fetch + parse, return diagnostics.
Used to identify which feeds are alive before adding them to rss_bundle.py.

Run: python scripts/probe_news_outlet_feeds.py
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx


@dataclass
class Candidate:
    outlet: str
    section: str
    url: str


# Candidate feeds organized by outlet family. Many publications expose
# section-level RSS even when they paywall the article body — the feed gives
# a headline + summary which is still useful in a stream.
CANDIDATES: list[Candidate] = [
    # ── New York Times — multiple sections ─────────────────────────────────
    Candidate("NYT", "HomePage", "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml"),
    Candidate("NYT", "World", "https://rss.nytimes.com/services/xml/rss/nyt/World.xml"),
    Candidate("NYT", "US", "https://rss.nytimes.com/services/xml/rss/nyt/US.xml"),
    Candidate("NYT", "Politics", "https://rss.nytimes.com/services/xml/rss/nyt/Politics.xml"),
    Candidate("NYT", "Business", "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"),
    Candidate("NYT", "Technology", "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml"),
    Candidate("NYT", "Science", "https://rss.nytimes.com/services/xml/rss/nyt/Science.xml"),
    Candidate("NYT", "Opinion", "https://rss.nytimes.com/services/xml/rss/nyt/Opinion.xml"),
    Candidate("NYT", "Magazine", "https://rss.nytimes.com/services/xml/rss/nyt/Magazine.xml"),
    Candidate("NYT", "Upshot", "https://rss.nytimes.com/services/xml/rss/nyt/Upshot.xml"),

    # ── Washington Post ────────────────────────────────────────────────────
    Candidate("WaPo", "Politics", "https://feeds.washingtonpost.com/rss/politics"),
    Candidate("WaPo", "World", "https://feeds.washingtonpost.com/rss/world"),
    Candidate("WaPo", "Business", "https://feeds.washingtonpost.com/rss/business"),
    Candidate("WaPo", "Technology", "https://feeds.washingtonpost.com/rss/business/technology"),
    Candidate("WaPo", "National", "https://feeds.washingtonpost.com/rss/national"),
    Candidate("WaPo", "Opinions", "https://feeds.washingtonpost.com/rss/opinions"),

    # ── Wall Street Journal — RSS is mostly headline-only, paywalled ─────
    Candidate("WSJ", "WorldNews", "https://feeds.a.dj.com/rss/RSSWorldNews.xml"),
    Candidate("WSJ", "MarketsMain", "https://feeds.a.dj.com/rss/RSSMarketsMain.xml"),
    Candidate("WSJ", "Technology", "https://feeds.a.dj.com/rss/RSSWSJD.xml"),
    Candidate("WSJ", "Opinion", "https://feeds.a.dj.com/rss/RSSOpinion.xml"),
    Candidate("WSJ", "USBusiness", "https://feeds.a.dj.com/rss/WSJcomUSBusiness.xml"),
    Candidate("WSJ", "Lifestyle", "https://feeds.a.dj.com/rss/RSSLifestyle.xml"),

    # ── Financial Times — section feeds (headline-only) ─────────────────────
    Candidate("FT", "Home", "https://www.ft.com/?format=rss"),
    Candidate("FT", "Companies", "https://www.ft.com/companies?format=rss"),
    Candidate("FT", "Markets", "https://www.ft.com/markets?format=rss"),
    Candidate("FT", "World", "https://www.ft.com/world?format=rss"),
    Candidate("FT", "US", "https://www.ft.com/us?format=rss"),
    Candidate("FT", "Tech", "https://www.ft.com/technology?format=rss"),
    Candidate("FT", "Opinion", "https://www.ft.com/opinion?format=rss"),

    # ── Bloomberg — limited public feeds ───────────────────────────────────
    Candidate("Bloomberg", "Markets", "https://feeds.bloomberg.com/markets/news.rss"),
    Candidate("Bloomberg", "Politics", "https://feeds.bloomberg.com/politics/news.rss"),
    Candidate("Bloomberg", "Technology", "https://feeds.bloomberg.com/technology/news.rss"),
    Candidate("Bloomberg", "Business", "https://feeds.bloomberg.com/business/news.rss"),
    Candidate("Bloomberg", "Wealth", "https://feeds.bloomberg.com/wealth/news.rss"),
    Candidate("Bloomberg", "Industries", "https://feeds.bloomberg.com/industries/news.rss"),

    # ── Reuters (RSS feeds were deprecated, but some still respond) ────────
    Candidate("Reuters", "WorldNews", "https://www.reutersagency.com/feed/?best-topics=political-general&post_type=best"),
    Candidate("Reuters", "Business", "https://www.reutersagency.com/feed/?best-topics=business-finance&post_type=best"),
    Candidate("Reuters", "Tech", "https://www.reutersagency.com/feed/?best-topics=tech&post_type=best"),

    # ── The Guardian — full feeds ──────────────────────────────────────────
    Candidate("Guardian", "World", "https://www.theguardian.com/world/rss"),
    Candidate("Guardian", "US", "https://www.theguardian.com/us-news/rss"),
    Candidate("Guardian", "Politics", "https://www.theguardian.com/politics/rss"),
    Candidate("Guardian", "Business", "https://www.theguardian.com/business/rss"),
    Candidate("Guardian", "Technology", "https://www.theguardian.com/technology/rss"),
    Candidate("Guardian", "Opinion", "https://www.theguardian.com/commentisfree/rss"),
    Candidate("Guardian", "Environment", "https://www.theguardian.com/environment/rss"),
    Candidate("Guardian", "Science", "https://www.theguardian.com/science/rss"),

    # ── BBC ────────────────────────────────────────────────────────────────
    Candidate("BBC", "World", "http://feeds.bbci.co.uk/news/world/rss.xml"),
    Candidate("BBC", "Business", "http://feeds.bbci.co.uk/news/business/rss.xml"),
    Candidate("BBC", "Tech", "http://feeds.bbci.co.uk/news/technology/rss.xml"),
    Candidate("BBC", "Politics", "http://feeds.bbci.co.uk/news/politics/rss.xml"),
    Candidate("BBC", "Science", "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),

    # ── Politico — verify the feed actually returns items ────────────────
    Candidate("Politico", "PoliticoPicks", "https://www.politico.com/rss/politicopicks.xml"),
    Candidate("Politico", "Congress", "https://www.politico.com/rss/congress.xml"),
    Candidate("Politico", "WhiteHouse", "https://www.politico.com/rss/whitehouse.xml"),
    Candidate("Politico", "Politics", "https://www.politico.com/rss/politics08.xml"),
    Candidate("Politico", "Healthcare", "https://www.politico.com/rss/healthcare.xml"),

    # ── The Hill ───────────────────────────────────────────────────────────
    Candidate("TheHill", "Homenews", "https://thehill.com/homenews/feed/"),
    Candidate("TheHill", "Tech", "https://thehill.com/policy/technology/feed/"),

    # ── NPR ─────────────────────────────────────────────────────────────────
    Candidate("NPR", "TopStories", "https://feeds.npr.org/1001/rss.xml"),
    Candidate("NPR", "WorldNews", "https://feeds.npr.org/1004/rss.xml"),
    Candidate("NPR", "Politics", "https://feeds.npr.org/1014/rss.xml"),
    Candidate("NPR", "Technology", "https://feeds.npr.org/1019/rss.xml"),
    Candidate("NPR", "Business", "https://feeds.npr.org/1006/rss.xml"),

    # ── Major US tech outlets (additions to existing) ─────────────────────
    Candidate("Engadget", "Main", "https://www.engadget.com/rss.xml"),
    Candidate("Gizmodo", "Main", "https://gizmodo.com/rss"),
    Candidate("CNET", "News", "https://www.cnet.com/rss/news/"),
    Candidate("ZDNET", "Main", "https://www.zdnet.com/news/rss.xml"),
    Candidate("VentureBeat", "Main", "https://venturebeat.com/feed/"),
    Candidate("9to5Mac", "Main", "https://9to5mac.com/feed/"),
    Candidate("MacRumors", "Main", "https://feeds.macrumors.com/MacRumors-All"),
    Candidate("AnandTech", "Main", "https://www.anandtech.com/rss/"),
    Candidate("Tom's Hardware", "Main", "https://www.tomshardware.com/feeds.xml"),
    Candidate("Restofworld", "Main", "https://restofworld.org/feed/latest/"),
    Candidate("TechmemeRiver", "Main", "https://www.techmeme.com/feed.xml"),

    # ── Business / finance (additions) ─────────────────────────────────────
    Candidate("MarketWatch", "TopStories", "https://feeds.marketwatch.com/marketwatch/topstories"),
    Candidate("MarketWatch", "RealTime", "https://feeds.marketwatch.com/marketwatch/realtimeheadlines"),
    Candidate("Forbes", "Tech", "https://www.forbes.com/innovation/feed/"),
    Candidate("Forbes", "Business", "https://www.forbes.com/business/feed/"),
    Candidate("Fortune", "Main", "https://fortune.com/feed/"),
    Candidate("Barron's", "Main", "https://www.barrons.com/feed/rssheader/realtimeheadlines"),
    Candidate("BusinessInsider", "Main", "https://markets.businessinsider.com/rss/news"),
    Candidate("Yahoo Finance", "Main", "https://finance.yahoo.com/news/rssindex"),
    Candidate("Investopedia", "Main", "https://www.investopedia.com/feedbuilder/feed/getfeed/?feedName=rss_articles"),

    # ── International / English-language ───────────────────────────────────
    Candidate("AlJazeera", "All", "https://www.aljazeera.com/xml/rss/all.xml"),
    Candidate("DerSpiegel", "International", "https://www.spiegel.de/international/index.rss"),
    Candidate("LeMonde", "EnglishIntl", "https://www.lemonde.fr/en/rss/une.xml"),
    Candidate("DW", "TopStories", "https://rss.dw.com/rdf/rss-en-all"),
    Candidate("FranceInfo", "Tech", "https://www.france24.com/en/tech/rss"),
    Candidate("CBC", "TopStories", "https://www.cbc.ca/cmlink/rss-topstories"),
    Candidate("ABCNews", "Main", "https://abcnews.go.com/abcnews/topstories"),
    Candidate("Independent", "Main", "https://www.independent.co.uk/news/rss"),
    Candidate("Telegraph", "Politics", "https://www.telegraph.co.uk/politics/rss.xml"),
    Candidate("Times of India", "Tech", "https://timesofindia.indiatimes.com/rssfeeds/66949542.cms"),
    Candidate("South China Morning Post", "Main", "https://www.scmp.com/rss/91/feed"),
    Candidate("Nikkei Asia", "Main", "https://asia.nikkei.com/rss/feed/nar"),

    # ── Politics / opinion (additions) ─────────────────────────────────────
    Candidate("Slate", "Main", "https://slate.com/feeds/all.rss"),
    Candidate("Vox", "Main", "https://www.vox.com/rss/index.xml"),
    Candidate("MotherJones", "Main", "https://www.motherjones.com/feed/"),
    Candidate("ForeignAffairs", "Main", "https://www.foreignaffairs.com/rss.xml"),
    Candidate("ForeignPolicy", "Main", "https://foreignpolicy.com/feed/"),
    Candidate("Time", "Main", "https://time.com/feed/"),
    Candidate("Newsweek", "Main", "https://www.newsweek.com/rss"),
    Candidate("TheNation", "Main", "https://www.thenation.com/feed/"),

    # ── Defense / security ─────────────────────────────────────────────────
    Candidate("DefenseNews", "Main", "https://www.defensenews.com/arc/outboundfeeds/rss/?outputType=xml"),
    Candidate("BreakingDefense", "Main", "https://breakingdefense.com/feed/"),
    Candidate("WarOnTheRocks", "Main", "https://warontherocks.com/feed/"),

    # ── Industry-specific (high signal) ────────────────────────────────────
    Candidate("Axios", "Main", "https://api.axios.com/feed/"),
    Candidate("STAT News", "Main", "https://www.statnews.com/feed/"),
    Candidate("Endpoints News", "Main", "https://endpts.com/feed/"),
    Candidate("Politico EU", "Main", "https://www.politico.eu/feed/"),
    Candidate("ProPublica", "Main", "https://www.propublica.org/feeds/propublica/main"),
    Candidate("ICIJ", "Main", "https://www.icij.org/feed/"),
    Candidate("CJR", "Main", "https://www.cjr.org/feed"),
]


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)"}


async def probe_one(client: httpx.AsyncClient, c: Candidate) -> dict:
    try:
        r = await client.get(c.url, headers=HEADERS, follow_redirects=True, timeout=15)
        if r.status_code != 200:
            return {"outlet": c.outlet, "section": c.section, "url": c.url,
                    "ok": False, "reason": f"HTTP {r.status_code}"}
        import feedparser
        parsed = feedparser.parse(r.content)
        n = len(parsed.entries) if parsed.entries else 0
        if n == 0:
            return {"outlet": c.outlet, "section": c.section, "url": c.url,
                    "ok": False, "reason": f"0 entries (bozo={parsed.bozo})"}
        # Body-richness check: average length of entry summary/content
        avg_chars = 0
        if parsed.entries:
            chars = []
            for e in parsed.entries[:5]:
                summary = e.get("summary", "") or ""
                content = ""
                if e.get("content"):
                    content = e["content"][0].get("value", "") if e["content"] else ""
                chars.append(max(len(summary), len(content)))
            avg_chars = sum(chars) // max(len(chars), 1)
        return {"outlet": c.outlet, "section": c.section, "url": c.url, "ok": True,
                "n_entries": n, "avg_body_chars": avg_chars,
                "feed_title": (parsed.feed.get("title", "") or "")[:60]}
    except Exception as e:
        return {"outlet": c.outlet, "section": c.section, "url": c.url,
                "ok": False, "reason": f"{type(e).__name__}: {str(e)[:80]}"}


async def main_async():
    sem = asyncio.Semaphore(20)
    async with httpx.AsyncClient(timeout=20) as client:
        async def one(c):
            async with sem:
                return await probe_one(client, c)
        t0 = time.time()
        results = await asyncio.gather(*[one(c) for c in CANDIDATES])
        elapsed = time.time() - t0

    print(f"Probed {len(results)} candidate feeds in {elapsed:.0f}s")
    print()

    by_outlet: dict[str, list] = {}
    for r in results:
        by_outlet.setdefault(r["outlet"], []).append(r)

    print("=== Per-outlet status ===")
    for outlet in sorted(by_outlet):
        rs = by_outlet[outlet]
        ok = [r for r in rs if r.get("ok")]
        print(f"\n{outlet}  ({len(ok)}/{len(rs)} working)")
        for r in rs:
            if r.get("ok"):
                print(f"  ✓ {r['section']:<14} n={r['n_entries']:>3}  avg_body={r['avg_body_chars']:>5}ch  {r['url']}")
            else:
                print(f"  ✗ {r['section']:<14} {r.get('reason','?'):<40}  {r['url']}")

    # Summary table
    print()
    print("=== Summary by body-richness ===")
    rich = [r for r in results if r.get("ok") and r.get("avg_body_chars", 0) >= 500]
    medium = [r for r in results if r.get("ok") and 100 <= r.get("avg_body_chars", 0) < 500]
    headline = [r for r in results if r.get("ok") and r.get("avg_body_chars", 0) < 100]
    print(f"  full-content (≥500 ch summary):   {len(rich)} feeds")
    print(f"  medium       (100-500 ch):        {len(medium)} feeds")
    print(f"  headline-only (<100 ch):           {len(headline)} feeds")
    print(f"  failed:                            {len(results) - len(rich) - len(medium) - len(headline)} feeds")


if __name__ == "__main__":
    asyncio.run(main_async())
