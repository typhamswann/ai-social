"""
Curated RSS bundle — a hand-listed set of high-signal feeds across
frontier AI labs, engineering blogs, top Substacks, news pubs, and podcasts.

Each feed is verified (fetch + parse) before being admitted as a source. Feeds
that fail verification are reported in the output but don't block the rest.

Once admitted, the existing world_context.ingest pipeline picks them up by
platform='rss' and fetches via RSSAdapter.

Run:
  python -m world_context.discovery.rss_bundle [--verify-only] [--ingest-now]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from .. import storage


@dataclass
class FeedSpec:
    name: str
    feed_url: str
    cluster: str | None = None         # topical_cluster
    tweet_role: str = "mainstream"     # for stage-4 routing
    is_primary: bool = True


# ── The bundle ──────────────────────────────────────────────────────────────
# Categories ordered by expected post-trigger value.

FEEDS: list[FeedSpec] = [
    # ── Frontier AI labs (research + product blogs) ─────────────────────────
    FeedSpec("Anthropic news", "https://www.anthropic.com/news/rss.xml", "ai_ml"),
    FeedSpec("Anthropic research", "https://www.anthropic.com/research/rss.xml", "ai_ml"),
    FeedSpec("OpenAI blog", "https://openai.com/blog/rss.xml", "ai_ml"),
    FeedSpec("Google DeepMind", "https://deepmind.google/discover/blog/rss.xml", "ai_ml"),
    FeedSpec("Google Research", "https://research.google/blog/rss/", "ai_ml"),
    FeedSpec("Meta AI", "https://ai.meta.com/blog/rss/", "ai_ml"),
    FeedSpec("Microsoft Research", "https://www.microsoft.com/en-us/research/feed/", "ai_ml"),
    FeedSpec("Apple ML Research", "https://machinelearning.apple.com/rss.xml", "ai_ml"),
    FeedSpec("Hugging Face blog", "https://huggingface.co/blog/feed.xml", "ai_ml"),
    FeedSpec("Mistral AI news", "https://mistral.ai/news/rss.xml", "ai_ml"),
    FeedSpec("Together AI", "https://www.together.ai/blog/rss.xml", "ai_ml"),
    FeedSpec("Cohere", "https://cohere.com/blog/rss.xml", "ai_ml"),
    FeedSpec("AI21 blog", "https://www.ai21.com/blog/rss.xml", "ai_ml"),
    FeedSpec("Replicate", "https://replicate.com/blog/rss", "ai_ml"),
    FeedSpec("Modal", "https://modal.com/blog/feed", "ai_ml"),
    FeedSpec("Anyscale", "https://www.anyscale.com/blog/rss.xml", "ai_ml"),
    FeedSpec("AI2", "https://allenai.org/blog/feed", "ai_ml"),
    FeedSpec("Databricks blog", "https://www.databricks.com/blog/feed", "ai_ml"),
    FeedSpec("Stanford HAI", "https://hai.stanford.edu/news/feed", "ai_ml"),
    FeedSpec("Berkeley BAIR", "https://bair.berkeley.edu/blog/feed.xml", "ai_ml"),
    FeedSpec("MIT CSAIL news", "https://www.csail.mit.edu/news/rss.xml", "ai_ml"),
    FeedSpec("EleutherAI", "https://blog.eleuther.ai/index.xml", "ai_ml"),
    FeedSpec("AI Alignment Forum", "https://www.alignmentforum.org/feed.xml", "ai_ml"),
    FeedSpec("LessWrong", "https://www.lesswrong.com/feed.xml", "weird_contrarian"),
    FeedSpec("METR", "https://metr.org/blog/feed", "ai_ml"),
    FeedSpec("Apollo Research", "https://www.apolloresearch.ai/blog?format=rss", "ai_ml"),

    # ── Hardware + AI infra ─────────────────────────────────────────────────
    FeedSpec("NVIDIA blog", "https://blogs.nvidia.com/feed/", "ai_ml"),
    FeedSpec("NVIDIA dev blog", "https://developer.nvidia.com/blog/feed", "ai_ml"),
    FeedSpec("Cerebras", "https://www.cerebras.net/feed/", "ai_ml"),
    FeedSpec("Groq", "https://groq.com/feed/", "ai_ml"),
    FeedSpec("SambaNova", "https://sambanova.ai/blog/feed", "ai_ml"),

    # ── Engineering blogs (top tier) ────────────────────────────────────────
    FeedSpec("Stripe blog", "https://stripe.com/blog/feed.rss", "software_eng"),
    FeedSpec("Cloudflare blog", "https://blog.cloudflare.com/rss/", "software_eng"),
    FeedSpec("Netflix Tech blog", "https://netflixtechblog.com/feed", "software_eng"),
    FeedSpec("Airbnb engineering", "https://medium.com/feed/airbnb-engineering", "software_eng"),
    FeedSpec("Uber engineering", "https://www.uber.com/en-US/blog/engineering/rss/", "software_eng"),
    FeedSpec("Spotify engineering", "https://engineering.atspotify.com/feed/", "software_eng"),
    FeedSpec("GitHub blog", "https://github.blog/feed/", "software_eng"),
    FeedSpec("Vercel blog", "https://vercel.com/atom", "software_eng"),
    FeedSpec("Discord engineering", "https://discord.com/category/engineering/rss", "software_eng"),
    FeedSpec("Pinterest engineering", "https://medium.com/feed/pinterest-engineering", "software_eng"),
    FeedSpec("LinkedIn engineering", "https://engineering.linkedin.com/blog.rss.html", "software_eng"),
    FeedSpec("Slack engineering", "https://slack.engineering/feed/", "software_eng"),
    FeedSpec("Linear blog", "https://linear.app/blog/rss.xml", "software_eng"),
    FeedSpec("Notion blog", "https://www.notion.so/blog/rss.xml", "software_eng"),
    FeedSpec("AWS news", "https://aws.amazon.com/blogs/aws/feed/", "software_eng"),
    FeedSpec("AWS ML blog", "https://aws.amazon.com/blogs/machine-learning/feed/", "ai_ml"),
    FeedSpec("Google Cloud", "https://cloud.google.com/blog/rss/", "software_eng"),

    # ── Major news publications (tech press) ────────────────────────────────
    FeedSpec("TechCrunch", "https://techcrunch.com/feed/", None),
    FeedSpec("The Verge", "https://www.theverge.com/rss/index.xml", None),
    FeedSpec("Wired", "https://www.wired.com/feed/rss", None),
    FeedSpec("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index", "software_eng"),
    FeedSpec("404 Media", "https://www.404media.co/rss", None),
    FeedSpec("MIT Tech Review", "https://www.technologyreview.com/feed", None),
    FeedSpec("IEEE Spectrum", "https://spectrum.ieee.org/customfeeds/feed/all-topics/rss", None),
    FeedSpec("Quanta Magazine", "https://www.quantamagazine.org/feed/", "hard_science"),
    FeedSpec("Engadget", "https://www.engadget.com/rss.xml", None),
    FeedSpec("Gizmodo", "https://gizmodo.com/rss", None),
    FeedSpec("CNET News", "https://www.cnet.com/rss/news/", None),
    FeedSpec("ZDNET", "https://www.zdnet.com/news/rss.xml", None),
    FeedSpec("VentureBeat", "https://venturebeat.com/feed/", None),
    FeedSpec("9to5Mac", "https://9to5mac.com/feed/", None),
    FeedSpec("MacRumors", "https://feeds.macrumors.com/MacRumors-All", None),
    FeedSpec("Tom's Hardware", "https://www.tomshardware.com/feeds.xml", "software_eng"),
    FeedSpec("Rest of World", "https://restofworld.org/feed/latest/", None),
    FeedSpec("Techmeme River", "https://www.techmeme.com/feed.xml", None),
    FeedSpec("The Register", "https://www.theregister.com/headlines.atom", "software_eng"),
    FeedSpec("Slashdot", "http://rss.slashdot.org/Slashdot/slashdotMain", "software_eng"),
    FeedSpec("Hacker Noon", "https://hackernoon.com/feed", None),
    FeedSpec("The New Stack", "https://thenewstack.io/feed/", "software_eng"),
    FeedSpec("TechRadar", "https://www.techradar.com/rss", None),
    FeedSpec("Fast Company", "https://www.fastcompany.com/latest/rss", None),
    FeedSpec("Quartz", "https://qz.com/rss", None),
    FeedSpec("Mashable", "https://mashable.com/feeds/rss/all", None),
    FeedSpec("Inc.", "https://www.inc.com/rss/", None),
    FeedSpec("The Markup", "https://themarkup.org/feeds/rss.xml", None),
    FeedSpec("Coda Story", "https://www.codastory.com/feed/", None),
    FeedSpec("Phoronix", "https://www.phoronix.com/rss.php", "software_eng"),
    FeedSpec("Hackaday", "https://hackaday.com/feed/", "software_eng"),

    # ── Newspapers — NYT (multi-section) ────────────────────────────────────
    FeedSpec("NYT HomePage", "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml", None),
    FeedSpec("NYT World", "https://rss.nytimes.com/services/xml/rss/nyt/World.xml", None),
    FeedSpec("NYT US", "https://rss.nytimes.com/services/xml/rss/nyt/US.xml", None),
    FeedSpec("NYT Politics", "https://rss.nytimes.com/services/xml/rss/nyt/Politics.xml", None),
    FeedSpec("NYT Business", "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml", "markets_macro"),
    FeedSpec("NYT Technology", "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml", None),
    FeedSpec("NYT Science", "https://rss.nytimes.com/services/xml/rss/nyt/Science.xml", "hard_science"),
    FeedSpec("NYT Opinion", "https://rss.nytimes.com/services/xml/rss/nyt/Opinion.xml", None),
    FeedSpec("NYT Magazine", "https://rss.nytimes.com/services/xml/rss/nyt/Magazine.xml", None),
    FeedSpec("NYT Upshot", "https://rss.nytimes.com/services/xml/rss/nyt/Upshot.xml", None),

    # ── Newspapers — Washington Post ────────────────────────────────────────
    FeedSpec("WaPo Politics", "https://feeds.washingtonpost.com/rss/politics", None),
    FeedSpec("WaPo World", "https://feeds.washingtonpost.com/rss/world", None),
    FeedSpec("WaPo Business", "https://feeds.washingtonpost.com/rss/business", "markets_macro"),
    FeedSpec("WaPo Technology", "https://feeds.washingtonpost.com/rss/business/technology", None),
    FeedSpec("WaPo National", "https://feeds.washingtonpost.com/rss/national", None),

    # ── WSJ public RSS is abandoned (last update Jan 2025) — Bluesky cross-
    #    posts at bsky.com/wsj.com are the only direct path. Items in pool
    #    via bsky:wsj.com (~100/48h, headline + ~150ch teaser).

    # ── Newspapers — Financial Times (headline-only, paywalled body) ──────
    FeedSpec("FT Home", "https://www.ft.com/?format=rss", None),
    FeedSpec("FT Companies", "https://www.ft.com/companies?format=rss", "markets_macro"),
    FeedSpec("FT Markets", "https://www.ft.com/markets?format=rss", "markets_macro"),
    FeedSpec("FT World", "https://www.ft.com/world?format=rss", None),
    FeedSpec("FT US", "https://www.ft.com/us?format=rss", None),
    FeedSpec("FT Tech", "https://www.ft.com/technology?format=rss", None),
    FeedSpec("FT Opinion", "https://www.ft.com/opinion?format=rss", None),

    # ── Newspapers — Bloomberg (limited public feeds) ──────────────────────
    FeedSpec("Bloomberg Markets", "https://feeds.bloomberg.com/markets/news.rss", "markets_macro"),
    FeedSpec("Bloomberg Politics", "https://feeds.bloomberg.com/politics/news.rss", None),
    FeedSpec("Bloomberg Technology", "https://feeds.bloomberg.com/technology/news.rss", None),
    FeedSpec("Bloomberg Business", "https://feeds.bloomberg.com/business/news.rss", "markets_macro"),
    FeedSpec("Bloomberg Wealth", "https://feeds.bloomberg.com/wealth/news.rss", None),
    FeedSpec("Bloomberg Industries", "https://feeds.bloomberg.com/industries/news.rss", None),

    # ── Newspapers — The Guardian (full-content RSS, ~900-1600ch summaries) ─
    FeedSpec("Guardian World", "https://www.theguardian.com/world/rss", None),
    FeedSpec("Guardian US", "https://www.theguardian.com/us-news/rss", None),
    FeedSpec("Guardian Politics", "https://www.theguardian.com/politics/rss", None),
    FeedSpec("Guardian Business", "https://www.theguardian.com/business/rss", "markets_macro"),
    FeedSpec("Guardian Technology", "https://www.theguardian.com/technology/rss", None),
    FeedSpec("Guardian Opinion", "https://www.theguardian.com/commentisfree/rss", None),
    FeedSpec("Guardian Environment", "https://www.theguardian.com/environment/rss", None),
    FeedSpec("Guardian Science", "https://www.theguardian.com/science/rss", "hard_science"),

    # ── Fox News (full article bodies, ~4-8kch each) ───────────────────────
    FeedSpec("Fox News Latest", "https://moxie.foxnews.com/google-publisher/latest.xml", None),
    FeedSpec("Fox News World", "https://moxie.foxnews.com/google-publisher/world.xml", None),
    FeedSpec("Fox News Tech", "https://moxie.foxnews.com/google-publisher/tech.xml", None),

    # ── NBC News ───────────────────────────────────────────────────────────
    FeedSpec("NBC News Top", "https://feeds.nbcnews.com/nbcnews/public/news", None),
    FeedSpec("NBC News World", "https://feeds.nbcnews.com/nbcnews/public/world", None),

    # ── CBS News ───────────────────────────────────────────────────────────
    FeedSpec("CBS News Main", "https://www.cbsnews.com/latest/rss/main", None),
    FeedSpec("CBS News World", "https://www.cbsnews.com/latest/rss/world", None),
    FeedSpec("CBS News US", "https://www.cbsnews.com/latest/rss/us", None),
    FeedSpec("CBS News Tech", "https://www.cbsnews.com/latest/rss/technology", None),

    # ── Sky News + LA Times ────────────────────────────────────────────────
    FeedSpec("Sky News Home", "https://feeds.skynews.com/feeds/rss/home.xml", None),
    FeedSpec("LA Times Local", "https://www.latimes.com/local/rss2.0.xml", None),
    FeedSpec("NYT Travel", "https://rss.nytimes.com/services/xml/rss/nyt/Travel.xml", None),

    # ── BBC (multi-section) ─────────────────────────────────────────────────
    FeedSpec("BBC World", "http://feeds.bbci.co.uk/news/world/rss.xml", None),
    FeedSpec("BBC Business", "http://feeds.bbci.co.uk/news/business/rss.xml", "markets_macro"),
    FeedSpec("BBC Technology", "http://feeds.bbci.co.uk/news/technology/rss.xml", None),
    FeedSpec("BBC Politics", "http://feeds.bbci.co.uk/news/politics/rss.xml", None),
    FeedSpec("BBC Science", "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml", "hard_science"),

    # ── NPR (multi-section, full-content) ───────────────────────────────────
    FeedSpec("NPR Top Stories", "https://feeds.npr.org/1001/rss.xml", None),
    FeedSpec("NPR World", "https://feeds.npr.org/1004/rss.xml", None),
    FeedSpec("NPR Politics", "https://feeds.npr.org/1014/rss.xml", None),
    FeedSpec("NPR Technology", "https://feeds.npr.org/1019/rss.xml", None),
    FeedSpec("NPR Business", "https://feeds.npr.org/1006/rss.xml", "markets_macro"),

    # ── US politics + opinion ──────────────────────────────────────────────
    FeedSpec("The Hill News", "https://thehill.com/homenews/feed/", None),
    FeedSpec("The Hill Tech", "https://thehill.com/policy/technology/feed/", None),
    FeedSpec("Slate", "https://slate.com/feeds/all.rss", None),
    FeedSpec("Vox", "https://www.vox.com/rss/index.xml", None),
    FeedSpec("Mother Jones", "https://www.motherjones.com/feed/", None),
    FeedSpec("Time", "https://time.com/feed/", None),
    FeedSpec("Newsweek", "https://www.newsweek.com/rss", None),
    FeedSpec("Foreign Affairs", "https://www.foreignaffairs.com/rss.xml", None),
    FeedSpec("Foreign Policy", "https://foreignpolicy.com/feed/", None),
    FeedSpec("ProPublica", "https://www.propublica.org/feeds/propublica/main", None),
    FeedSpec("ICIJ", "https://www.icij.org/feed/", None),
    FeedSpec("CJR", "https://www.cjr.org/feed", None),

    # ── Defense + national security ────────────────────────────────────────
    FeedSpec("Defense News", "https://www.defensenews.com/arc/outboundfeeds/rss/?outputType=xml", None),
    FeedSpec("Breaking Defense", "https://breakingdefense.com/feed/", None),
    FeedSpec("War on the Rocks", "https://warontherocks.com/feed/", None),

    # ── Business + finance ─────────────────────────────────────────────────
    FeedSpec("MarketWatch Top Stories", "https://feeds.marketwatch.com/marketwatch/topstories", "markets_macro"),
    FeedSpec("MarketWatch RealTime", "https://feeds.marketwatch.com/marketwatch/realtimeheadlines", "markets_macro"),
    FeedSpec("Forbes Tech", "https://www.forbes.com/innovation/feed/", None),
    FeedSpec("Forbes Business", "https://www.forbes.com/business/feed/", "markets_macro"),
    FeedSpec("Fortune", "https://fortune.com/feed/", "markets_macro"),
    FeedSpec("Business Insider Markets", "https://markets.businessinsider.com/rss/news", "markets_macro"),
    FeedSpec("Yahoo Finance", "https://finance.yahoo.com/news/rssindex", "markets_macro"),

    # ── International (English-language) ────────────────────────────────────
    FeedSpec("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml", None),
    FeedSpec("Der Spiegel International", "https://www.spiegel.de/international/index.rss", None),
    FeedSpec("Le Monde English", "https://www.lemonde.fr/en/rss/une.xml", None),
    FeedSpec("DW Top Stories", "https://rss.dw.com/rdf/rss-en-all", None),
    FeedSpec("CBC Top Stories", "https://www.cbc.ca/cmlink/rss-topstories", None),
    FeedSpec("ABC News Top Stories", "https://abcnews.go.com/abcnews/topstories", None),
    FeedSpec("The Independent", "https://www.independent.co.uk/news/rss", None),
    FeedSpec("Telegraph Politics", "https://www.telegraph.co.uk/politics/rss.xml", None),
    FeedSpec("Times of India Tech", "https://timesofindia.indiatimes.com/rssfeeds/66949542.cms", None),
    FeedSpec("South China Morning Post", "https://www.scmp.com/rss/91/feed", None),
    FeedSpec("Nikkei Asia", "https://asia.nikkei.com/rss/feed/nar", None),

    # ── Existing high-signal aggregators / commentary ──────────────────────
    FeedSpec("The Atlantic", "https://www.theatlantic.com/feed/all/", None),
    FeedSpec("New Yorker", "https://www.newyorker.com/feed/everything", None),
    FeedSpec("The Economist", "https://www.economist.com/the-world-this-week/rss.xml", "markets_macro"),
    FeedSpec("Semafor", "https://www.semafor.com/feed.xml", None),
    FeedSpec("Axios", "https://api.axios.com/feed/", None),
    FeedSpec("Politico EU", "https://www.politico.eu/feed/", None),
    FeedSpec("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html", "markets_macro"),

    # ── Top tech-focused publications / commentary ─────────────────────────
    FeedSpec("Stratechery", "https://stratechery.com/feed/", None),
    FeedSpec("Pirate Wires", "https://www.piratewires.com/feed", None),
    FeedSpec("Platformer", "https://www.platformer.news/feed", None),
    FeedSpec("Big Technology", "https://www.bigtechnology.com/feed", None),
    FeedSpec("Last Week in AI", "https://lastweekin.ai/feed", "ai_ml"),
    FeedSpec("Import AI", "https://jack-clark.net/feed/", "ai_ml"),
    FeedSpec("The Pragmatic Engineer", "https://newsletter.pragmaticengineer.com/feed", "software_eng"),

    # ── Substack high-signal (newsletter primary) ───────────────────────────
    FeedSpec("Astral Codex Ten", "https://www.astralcodexten.com/feed", "weird_contrarian"),
    FeedSpec("Slow Boring", "https://www.slowboring.com/feed", None),
    FeedSpec("Marginal Revolution", "https://marginalrevolution.com/feed", None),
    FeedSpec("Money Stuff (Levine)", "https://www.bloomberg.com/feed/podcast/money-stuff.xml", "markets_macro"),
    FeedSpec("The Diff (Hobart)", "https://www.thediff.co/feed", "markets_macro"),
    FeedSpec("Doomberg", "https://doomberg.substack.com/feed", "markets_macro"),
    FeedSpec("Construction Physics", "https://www.construction-physics.com/feed", None),
    FeedSpec("Roots of Progress", "https://rootsofprogress.org/feed.xml", None),
    FeedSpec("Noah Smith", "https://www.noahpinion.blog/feed", None),
    FeedSpec("Sinocism", "https://sinocism.com/feed", None),
    FeedSpec("ChinaTalk", "https://www.chinatalk.media/feed", None),
    FeedSpec("Volts (David Roberts)", "https://www.volts.wtf/feed", None),
    FeedSpec("Heatmap News", "https://heatmap.news/feed", None),
    FeedSpec("Endpoints News", "https://endpts.com/feed/", "health_longevity"),
    FeedSpec("In the Pipeline (Lowe)", "https://www.science.org/blogs/pipeline/feed", "health_longevity"),
    FeedSpec("Eric Topol Ground Truths", "https://erictopol.substack.com/feed", "health_longevity"),
    FeedSpec("SemiAnalysis (Patel)", "https://semianalysis.com/feed/", "ai_ml"),
    FeedSpec("Asianometry", "https://www.asianometry.com/feed", "hard_science"),
    FeedSpec("Razib Khan", "https://www.razibkhan.com/feed", None),

    # ── Curated paper feeds ─────────────────────────────────────────────────
    FeedSpec("Hugging Face Papers", "https://jamesg.blog/hf-papers.xml", "ai_ml"),  # community-curated mirror
    FeedSpec("arXiv cs.AI new", "http://export.arxiv.org/rss/cs.AI", "ai_ml"),
    FeedSpec("arXiv cs.LG new", "http://export.arxiv.org/rss/cs.LG", "ai_ml"),
    FeedSpec("arXiv cs.CL new", "http://export.arxiv.org/rss/cs.CL", "ai_ml"),

    # ── Standards / IETF / kernel ───────────────────────────────────────────
    FeedSpec("LWN.net (kernel)", "https://lwn.net/headlines/rss", "software_eng"),
    FeedSpec("Linux kernel newbies", "https://kernelnewbies.org/LinuxChanges?action=rss_rc&unique=1&page=LinuxChanges&ddiffs=1", "software_eng"),

    # ── Frontier biotech / climate ──────────────────────────────────────────
    FeedSpec("Carbon Brief", "https://www.carbonbrief.org/feed", None),
    FeedSpec("STAT News", "https://www.statnews.com/feed/", "health_longevity"),
    FeedSpec("FierceBiotech", "https://www.fiercebiotech.com/rss/xml", "health_longevity"),

    # ── Verified-working AI/eng startup blogs ──────────────────────────────
    FeedSpec("LangChain blog", "https://blog.langchain.dev/rss/", "ai_ml"),
    FeedSpec("Anyscale blog (alt)", "https://anyscale.com/blog/feed", "ai_ml"),
    FeedSpec("a16z blog", "https://a16z.com/feed/", "markets_macro"),
    FeedSpec("a16z AI", "https://a16z.com/category/ai/feed/", "ai_ml"),
    FeedSpec("Sequoia perspectives", "https://www.sequoiacap.com/article/feed/", "markets_macro"),
    FeedSpec("Stripe Press", "https://press.stripe.com/feed.xml", None),
    FeedSpec("YC blog", "https://www.ycombinator.com/blog/rss", "markets_macro"),
    FeedSpec("Pinecone blog", "https://www.pinecone.io/blog/feed/", "ai_ml"),
]


# ── Verification + admission ────────────────────────────────────────────────

async def verify_one(client: httpx.AsyncClient, spec: FeedSpec) -> dict:
    """Try to fetch + parse a feed. Return diagnostics including freshness —
    a feed that returns 200 OK with 50 entries but whose newest entry is from
    2 years ago is just as broken as a 404, and we won't accept it."""
    try:
        r = await client.get(spec.feed_url, headers={"User-Agent": "ai-social-bot/0.1"},
                             follow_redirects=True, timeout=15)
        if r.status_code != 200:
            return {"name": spec.name, "url": spec.feed_url, "ok": False,
                    "reason": f"HTTP {r.status_code}"}
        # Parse with feedparser
        import feedparser
        from datetime import datetime, timezone
        parsed = feedparser.parse(r.content)
        n_entries = len(parsed.entries) if parsed.entries else 0
        if n_entries == 0:
            return {"name": spec.name, "url": spec.feed_url, "ok": False,
                    "reason": f"0 entries (bozo={parsed.bozo})"}
        # Newest-entry freshness check
        newest_dt: datetime | None = None
        for e in parsed.entries[:10]:
            for key in ("published_parsed", "updated_parsed"):
                t = e.get(key)
                if t:
                    try:
                        dt = datetime(*t[:6], tzinfo=timezone.utc)
                        if newest_dt is None or dt > newest_dt:
                            newest_dt = dt
                    except Exception:
                        pass
        age_days = None
        if newest_dt:
            age_days = (datetime.now(timezone.utc) - newest_dt).days
            # Reject feeds whose newest entry is more than 90 days old —
            # they are effectively abandoned even if HTTP-reachable.
            if age_days > 90:
                return {"name": spec.name, "url": spec.feed_url, "ok": False,
                        "reason": f"stale ({age_days}d since newest entry)"}
        return {"name": spec.name, "url": spec.feed_url, "ok": True,
                "n_entries": n_entries,
                "newest_age_days": age_days,
                "feed_title": parsed.feed.get("title", "")[:60]}
    except Exception as e:
        return {"name": spec.name, "url": spec.feed_url, "ok": False,
                "reason": f"{type(e).__name__}"}


async def verify_all(specs: list[FeedSpec], concurrency: int = 12) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    results = []
    async with httpx.AsyncClient(timeout=20) as client:
        async def one(s):
            async with sem:
                return await verify_one(client, s)
        results = await asyncio.gather(*[one(s) for s in specs])
    return results


def admit_feeds(specs: list[FeedSpec], verify_results: list[dict]) -> dict:
    """Insert verified feeds as sources. Skip already-admitted ones."""
    admitted = 0
    skipped_existing = 0
    skipped_unverified = 0
    with storage.connect() as con:
        for spec, result in zip(specs, verify_results):
            if not result.get("ok"):
                skipped_unverified += 1
                continue
            domain = urlparse(spec.feed_url).netloc.lower().replace("www.", "")
            source_id = f"rss:{domain}/{spec.name.lower().replace(' ', '_')[:30]}"
            existing = con.execute(
                "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
            ).fetchone()
            if existing:
                skipped_existing += 1
                continue
            con.execute(
                "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                "topical_cluster, is_primary, audience_size, discovery_path, "
                "ingest_config, freshness_target_h, status, tweet_role) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [source_id, "rss", spec.feed_url, spec.name,
                 spec.cluster, spec.is_primary, -1,
                 json.dumps({"strategy": "curated_rss_bundle"}),
                 json.dumps({"feed_title": result.get("feed_title", "")}),
                 6, "active", spec.tweet_role],
            )
            admitted += 1
        con.commit()
    return {"admitted": admitted, "skipped_existing": skipped_existing,
            "skipped_unverified": skipped_unverified}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true",
                    help="Just verify feeds, don't admit")
    args = ap.parse_args()

    print(f"Verifying {len(FEEDS)} feeds…")
    t0 = time.time()
    results = asyncio.run(verify_all(FEEDS))
    elapsed = time.time() - t0
    n_ok = sum(1 for r in results if r.get("ok"))
    n_fail = len(results) - n_ok
    print(f"  done in {elapsed:.0f}s — {n_ok} OK, {n_fail} fail")
    print()
    print("=== Failures ===")
    for r in results:
        if not r.get("ok"):
            print(f"  ✗ {r['name']:<35} {r['url'][:60]:<60} → {r.get('reason')}")
    print()
    print("=== Successes (sample) ===")
    for r in results[:20]:
        if r.get("ok"):
            print(f"  ✓ {r['name']:<35} {r['n_entries']:>3} entries — {r.get('feed_title', '')[:40]}")

    if args.verify_only:
        return

    out = admit_feeds(FEEDS, results)
    print()
    print(f"=== Admission ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
