"""Shared Playwright capture infrastructure for article_share + tweet_screenshot.

Architectural notes:
  - A SINGLE Chromium process is launched lazily on first capture call, and
    held in module-global state for the rest of the engagement run. Two
    contexts (desktop + iPhone) sit on top of it. This mirrors what
    podcast_clip_extractor does with ffmpeg — pay the launch cost once.
  - Per-source bot-friendliness is tracked in-memory via SOURCE_ALLOWLIST
    (initial conservative list). When a capture trips one of the bot-block
    pages, we add the source to BAD_RUNTIME and skip it for the rest of
    the run; the variant picker falls back to LINK_ONLY.
  - Ad-network requests are blocked via a route handler so we don't end up
    capturing a screenshot dominated by a banner ad.
  - Cookie banners and consent modals are dismissed best-effort before
    capture.
"""
from __future__ import annotations

import atexit
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright, Page, BrowserContext, Playwright, Browser


# Playwright's sync API runs an asyncio loop in the thread that called
# sync_playwright().start(). Cross-thread access raises
# "cannot switch to a different thread" errors. We use a dedicated
# single-thread executor: ALL Playwright operations are submitted to it
# and run sequentially in the same worker thread. This gives us:
#   - thread-safe access from the engagement runner's many workers
#   - implicit serialization (max_workers=1)
#   - a single asyncio event loop that lives for the process lifetime
PW_LOCK = threading.Lock()  # kept for legacy callers; new code uses run_pw()
_pw_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pw-worker")

_T = TypeVar("_T")


def run_pw(fn: Callable[..., _T], *args, **kwargs) -> _T:
    """Run a Playwright-touching function in the dedicated PW thread."""
    return _pw_executor.submit(fn, *args, **kwargs).result()


# ── Bot-friendliness allowlist (Phase 2 conservative default) ────────────────
# Domains we've verified accept headless captures without bot-blocks.
# Sources outside this list are skipped — the variant picker falls back
# to LINK_ONLY for them. Add to this list as you verify each source.
SOURCE_ALLOWLIST_DOMAINS: frozenset[str] = frozenset({
    "arxiv.org", "ar5iv.labs.arxiv.org",
    "substack.com",     # any *.substack.com
    "github.com",
    "ycombinator.com", "news.ycombinator.com",
    "arstechnica.com",
    "theregister.com",
    "slashdot.org",
    "lwn.net",
    "thenewstack.io",
    "huggingface.co",
    "semianalysis.com",
    "noahpinion.blog",
    "lesswrong.com",
    "stratechery.com",
    # Tech blogs that historically don't bot-block
    "simonwillison.net",
    "interconnects.ai",
    "anthropic.com",
    "openai.com",
    "ai.googleblog.com",
    "research.google",
})

# Domains we've actively confirmed BOT-BLOCK headless captures. Pre-populate
# from observation; runtime auto-additions go in BAD_RUNTIME.
SOURCE_BLOCKLIST_DOMAINS: frozenset[str] = frozenset({
    "fastcompany.com",   # slider CAPTCHA from DataDome
    "nytimes.com",       # paywall + bot detection
    "wsj.com",
    "bloomberg.com",
    "ft.com",
    "newyorker.com",
    "theatlantic.com",
})

# Runtime-discovered failures (this-process only)
BAD_RUNTIME: set[str] = set()


def domain_for_url(url: str) -> str:
    """Extract the registered domain (last 2 labels)."""
    try:
        host = urlparse(url).hostname or ""
        parts = host.lower().split(".")
        if len(parts) >= 2:
            return ".".join(parts[-2:])
        return host
    except Exception:
        return ""


def is_capture_eligible(url: str) -> bool:
    """True unless the URL's domain is on the blocklist or has failed at
    runtime. Used as a coarse gate before we even attempt a capture.
    Permissive by default — fine-grained "is this site clean enough to
    actually screenshot" is decided downstream by is_screenshot_clean()."""
    dom = domain_for_url(url)
    if not dom:
        return False
    if dom in BAD_RUNTIME or dom in SOURCE_BLOCKLIST_DOMAINS:
        return False
    NON_ARTICLE = {
        "twitter.com", "x.com", "bsky.app", "mastodon.social",
        "reddit.com", "news.ycombinator.com",
        "facebook.com", "instagram.com", "linkedin.com", "youtube.com",
        "techmeme.com",
    }
    if dom in NON_ARTICLE:
        return False
    return True


# ── Clean-screenshot allowlist ────────────────────────────────────────────────
# Domains that render cleanly in headless captures without cookie banners,
# privacy modals, sticky navs, paywall walls, or sign-in popups eating the
# viewport. The test rig at scripts/test_article_capture_strategies.py
# confirmed each entry visually.
#
# Anything NOT on this list gets a LINK_ONLY variant from the article variant
# picker — Frame-B link card alone, no image. The reasoning: I'd rather have
# zero screenshot than a screenshot with a "Your privacy" banner covering
# half of it. Real Tech-Twitter users don't post those either; they dismiss
# the banner first.
CLEAN_SCREENSHOT_DOMAINS: frozenset[str] = frozenset({
    "substack.com",          # all *.substack.com — uniformly clean
    "arxiv.org",             # arxiv path renders ARXIV_ABSTRACT separately
    "ar5iv.labs.arxiv.org",
    "github.com",
    "huggingface.co",
    "ycombinator.com",       # HN itself is brutalist flat HTML
    "arstechnica.com",       # slim header, no cookie banners (confirmed in test rig)
    # Researcher / engineer personal blogs (no cookie law applies; minimal chrome)
    "simonwillison.net",
    "interconnects.ai",
    "lesswrong.com",
    "marginalrevolution.com",  # plain blog, no banners
    "danluu.com",
    "paulgraham.com",
    "stratechery.com",
    "every.to",
    "notboring.co",
    # Lab blogs (clean publisher chrome, no consent banners)
    "anthropic.com",
    "openai.com",
    "deepmind.com",
    "mistral.ai",
    # Documentation / static-site hosts
    "research.google",
    "ai.googleblog.com",
})


def is_screenshot_clean(url: str) -> bool:
    """True iff the URL's domain reliably renders without blocking overlays
    (cookie banners, privacy modals, sticky navs, sign-in popups, paywalls).

    Sites on this allowlist were visually confirmed clean via the capture
    strategy test rig. Everything else falls through to LINK_ONLY.

    Substack: all *.substack.com are treated as clean (uniform Substack chrome,
    just the subscribe widget which we already include as authentic substack
    screenshot tell)."""
    dom = domain_for_url(url)
    if not dom:
        return False
    if dom.endswith("substack.com"):
        return True
    return dom in CLEAN_SCREENSHOT_DOMAINS


# ── Ad-network blocklist (route handler) ──────────────────────────────────────
_AD_HOSTS: tuple[str, ...] = (
    "googlesyndication.com", "googletagservices.com", "googletagmanager.com",
    "doubleclick.net", "google-analytics.com",
    "amazon-adsystem.com", "adsafeprotected.com", "scorecardresearch.com",
    "outbrain.com", "taboola.com", "criteo.com", "pubmatic.com",
    "rubiconproject.com", "openx.net", "facebook.net", "connect.facebook.net",
    "ads-twitter.com", "permutive.com", "moatads.com", "branch.io",
    "snigel.com", "indexww.com", "yieldmo.com", "33across.com",
)


def _block_ads(route, request) -> None:
    """Playwright route handler — abort any request to known ad networks."""
    if any(host in request.url for host in _AD_HOSTS):
        return route.abort()
    return route.continue_()


# ── Cookie / consent banner dismissal ────────────────────────────────────────
_BANNER_SELECTORS: tuple[str, ...] = (
    'button:has-text("Accept all")',
    'button:has-text("Accept All")',
    'button:has-text("Accept Cookies")',
    'button:has-text("Accept")',
    'button:has-text("I agree")',
    'button:has-text("I Agree")',
    'button:has-text("Got it")',
    'button:has-text("OK")',
    'button:has-text("Allow all")',
    'button[aria-label*="ccept"]',
    'button[aria-label*="lose"]',
    '[id*="cookie"] button',
    '[class*="cookie"] button',
    '[class*="consent"] button[class*="accept"]',
)


def dismiss_banners(page: Page) -> None:
    """Best-effort: click common cookie / GDPR consent buttons. Silent on
    failure — many pages have no banner."""
    for sel in _BANNER_SELECTORS:
        try:
            btn = page.locator(sel).first
            if btn and btn.is_visible(timeout=400):
                btn.click(timeout=800)
                page.wait_for_timeout(250)
                return
        except Exception:
            continue


# ── Bot-block detection ──────────────────────────────────────────────────────
_BOT_BLOCK_PHRASES: tuple[str, ...] = (
    "verification required",
    "access is temporarily restricted",
    "are you a robot",
    "automated activity",
    "captcha",
    "please verify you are a human",
    "checking your browser",
    "cloudflare",   # only when accompanied by other markers; rough heuristic
)


def detect_bot_block(page: Page) -> str | None:
    """Inspect the page text for bot-block tells. Returns the matched phrase
    or None. Called after page-load + banner-dismissal, before screenshot."""
    try:
        body_text = (page.evaluate("document.body && document.body.innerText || ''") or "").lower()
        for phrase in _BOT_BLOCK_PHRASES:
            if phrase in body_text:
                return phrase
    except Exception:
        return None
    return None


# ── Browser lifecycle (lazy singleton) ───────────────────────────────────────
_pw: Playwright | None = None
_browser: Browser | None = None
_desktop_ctx: BrowserContext | None = None
_iphone_ctx: BrowserContext | None = None


def _ensure_browser() -> tuple[BrowserContext, BrowserContext]:
    """Launch Chromium + create both contexts on first call. Idempotent."""
    global _pw, _browser, _desktop_ctx, _iphone_ctx
    if _desktop_ctx is not None and _iphone_ctx is not None:
        return _desktop_ctx, _iphone_ctx

    _pw = sync_playwright().start()
    _browser = _pw.chromium.launch(headless=True)
    _desktop_ctx = _browser.new_context(
        viewport={"width": 1280, "height": 1600},
        device_scale_factor=2,   # retina — sharper text in all captures
        user_agent=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_4) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/17.0 Safari/605.1.15"
        ),
    )
    iphone = _pw.devices["iPhone 14 Pro"]
    iphone_real_ua = (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_3 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) "
        "CriOS/120.0.6099.119 Mobile/15E148 Safari/604.1"
    )
    _iphone_ctx = _browser.new_context(
        **{**iphone, "user_agent": iphone_real_ua,
           "locale": "en-US",
           "extra_http_headers": {
               "Accept-Language": "en-US,en;q=0.9",
               "Sec-Ch-Ua": '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
               "Sec-Ch-Ua-Mobile": "?1",
               "Sec-Ch-Ua-Platform": '"iOS"',
           }},
    )
    _iphone_ctx.add_init_script(
        "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
    )
    atexit.register(_shutdown)
    return _desktop_ctx, _iphone_ctx


def _shutdown() -> None:
    global _pw, _browser, _desktop_ctx, _iphone_ctx
    try:
        if _browser is not None:
            _browser.close()
    except Exception:
        pass
    try:
        if _pw is not None:
            _pw.stop()
    except Exception:
        pass
    _pw = _browser = _desktop_ctx = _iphone_ctx = None


def get_desktop_context() -> BrowserContext:
    return _ensure_browser()[0]


def get_iphone_context() -> BrowserContext:
    return _ensure_browser()[1]


# ── Capture wrapper with retry + bot-block handling ──────────────────────────
class CaptureError(RuntimeError):
    """Raised when a capture fails after retries — caller falls back to
    LINK_ONLY for the variant."""


def open_page(ctx: BrowserContext, url: str, *,
              wait_until: str = "domcontentloaded",
              timeout_ms: int = 30_000,
              block_ads: bool = True,
              settle_ms: int = 1500) -> Page:
    """Open the URL, dismiss banners, return the Page. Raises CaptureError
    on bot-block or page-load failure."""
    page = ctx.new_page()
    if block_ads:
        page.route("**/*", _block_ads)
    try:
        page.goto(url, wait_until=wait_until, timeout=timeout_ms)
    except Exception as e:
        page.close()
        raise CaptureError(f"goto failed: {e!r}") from e
    page.wait_for_timeout(settle_ms)
    dismiss_banners(page)
    page.wait_for_timeout(300)
    dismiss_banners(page)  # second pass for layered banners
    phrase = detect_bot_block(page)
    if phrase:
        dom = domain_for_url(url)
        if dom:
            BAD_RUNTIME.add(dom)
        page.close()
        raise CaptureError(f"bot-block detected: {phrase}")
    return page
