"""
Generate Twitter-style profiles (name, handle, bio, location, followers, etc.)
for personas. Saved to `personas/<pid>/profile.json`.

For each persona:
  1. Sample style class for display name (firstname_lastname / firstname_only / lowercase / etc.)
     using the empirical distribution observed in real-Twitter data.
  2. Sample handle style (letters_only / letters_then_digits / underscore / etc.).
  3. Sample bio shape (empty / one_liner / role_resume / tagline / interests_list / etc.).
  4. Sample location directive (empty / real city / country / joke).
  5. Sample followers/following/created_at/statuses_count from archetype-conditioned
     log-normal distributions.
  6. LLM call (deepseek-chat) to generate name + handle + bio + location text,
     given the persona context + sampled style/shape directives + hard privacy rules.
  7. Persist to profile.json.

Run:
  python scripts/generate_profiles.py                # all 58 personas-with-posts
  python scripts/generate_profiles.py --pid p_...    # single
  python scripts/generate_profiles.py --pids a,b,c   # several
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))
from world_context import config as wc_config  # noqa: E402

PERSONAS_DIR = WORKSPACE / "personas"
ENG_DIR = WORKSPACE / "data" / "engagement"

# ---------------------------------------------------------------------------
# Empirical-distribution sampling
# ---------------------------------------------------------------------------

NAME_STYLES = [
    ("firstname_lastname",   0.35),  # "Alex Chen"
    ("firstname_only",       0.18),  # "Mira"
    ("single_word_title",    0.10),  # "Plausible"
    ("lowercase_one_word",   0.09),  # "vitus"
    ("three_plus_words",     0.09),  # "Plausibly Deniable Person"
    ("with_emoji",           0.07),  # "Mira ✨"
    ("with_parenthetical",   0.06),  # "Alex (e/acc)"
    ("with_digit",           0.03),  # "alex42"
    ("name_with_role_suffix",0.03),  # "Mira | building"
]

HANDLE_STYLES = [
    ("letters_only",                    0.63),  # achen
    ("letters_then_digits",             0.15),  # achen22, mira97
    ("letters_underscore_letters",      0.11),  # alex_chen
    ("has_underscore",                  0.04),  # _achen
    ("mixed_letters_digits",            0.03),  # a3lex9
    ("underscore_with_digits",          0.02),  # alex_22
    ("garbage_alphanumeric",            0.02),  # j8X7zwLk2
]

BIO_SHAPES = [
    ("empty",                0.17),  # ""
    ("role_resume",          0.20),  # "PM at fintech. Prev infra. NYC."
    ("tagline_with_projects",0.13),  # "building stuff. https://x.co/..."
    ("interests_list",       0.10),  # "linux, brutalist arch, espresso, dogs"
    ("one_liner_aphorism",   0.10),  # "the only way out is through"
    ("affiliation_only",     0.08),  # "PhD candidate, math"
    ("link_stack",           0.05),  # 4-5 emoji+link lines
    ("snarky_quip",          0.06),  # "i have opinions about your migrations"
    ("normie_intro",         0.06),  # "girl dad. dog dad. recovering lawyer."
    ("political_signal",     0.05),  # "🇺🇦 Slava Ukraini. ❤️🤍💙"
]

LOCATION_DIRECTIVES = [
    ("empty",            0.41),
    ("real_us_city",     0.20),  # "Chicago, IL"
    ("real_world_city",  0.15),  # "Lagos" / "Berlin" / "Tokyo"
    ("country_only",     0.07),  # "Australia"
    ("region_only",      0.04),  # "Pacific Northwest"
    ("joke",             0.05),  # "Uranus" / "the cloud" / "your mom's house"
    ("vague_abstract",   0.04),  # "Earth" / "the internet"
    ("two_cities_slash", 0.04),  # "London / NYC"
]

# Pronouns (currently very rare on Twitter — was 0% in our sample, but not zero overall)
PRONOUN_PROB = 0.04

# Log-normal parameters per archetype: (log_mean, sigma), plus a verified prob threshold.
# Calibrated to match the empirical Twitter follower distribution (p50≈1K, p99≈1.2M)
# but archetype-shifted.
ARCHETYPE_FOLLOWERS = {
    "principal":         (8.5, 2.0),   # median ~5K
    "brand":             (8.0, 1.8),   # median ~3K
    "journalist":        (7.5, 1.7),   # median ~1.8K
    "analyst":           (6.5, 1.8),   # median ~660
    "anon_intellectual": (5.5, 1.6),   # median ~244
    "shitposter":        (6.0, 1.7),   # median ~400
    "news_amplifier":    (4.5, 1.4),   # median ~90
    "generalist":        (6.0, 1.7),   # median ~400
}

# Account creation year — weighted slightly toward newer accounts, but with a long tail
ACCOUNT_AGE_YEARS = [
    (2008, 0.02), (2009, 0.04), (2010, 0.03), (2011, 0.03), (2012, 0.03),
    (2013, 0.03), (2014, 0.04), (2015, 0.05), (2016, 0.05), (2017, 0.06),
    (2018, 0.06), (2019, 0.07), (2020, 0.08), (2021, 0.10), (2022, 0.10),
    (2023, 0.08), (2024, 0.07), (2025, 0.06),
]


def deterministic_rng(pid: str) -> random.Random:
    h = hashlib.sha256(pid.encode()).hexdigest()
    return random.Random(int(h[:8], 16))


def weighted_pick(rng: random.Random, items: list[tuple]):
    total = sum(w for _, w in items)
    r = rng.uniform(0, total)
    upto = 0.0
    for v, w in items:
        upto += w
        if upto >= r:
            return v
    return items[-1][0]


def sample_followers(rng: random.Random, archetype: str) -> int:
    log_mean, sigma = ARCHETYPE_FOLLOWERS.get(archetype, ARCHETYPE_FOLLOWERS["generalist"])
    val = math.exp(rng.gauss(log_mean, sigma))
    return max(0, min(int(val), 5_000_000))


def sample_following(rng: random.Random, followers: int, archetype: str) -> int:
    """Following count is loosely correlated with followers but very noisy.
    Real Twitter: median following ~300-500, often roughly log-correlated with followers."""
    base = max(50, int(followers ** 0.55))
    return max(20, int(base * rng.uniform(0.4, 2.5)))


def sample_created_at(rng: random.Random) -> dt.date:
    year = weighted_pick(rng, ACCOUNT_AGE_YEARS)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return dt.date(year, month, day)


def sample_statuses(rng: random.Random, followers: int, created: dt.date) -> int:
    """Tweet count scales with account age × posting cadence × followers loosely."""
    today = dt.date(2026, 5, 1)
    age_years = max(0.5, (today - created).days / 365)
    # Active accounts post 2-50 times a day; lurkers post a few times a year.
    posts_per_year = max(5, int(rng.lognormvariate(math.log(200), 1.4)))
    # Higher-follower accounts tend to be slightly more active
    if followers > 10_000:
        posts_per_year = int(posts_per_year * rng.uniform(1.2, 2.0))
    return max(0, int(posts_per_year * age_years))


def sample_verified(rng: random.Random, followers: int) -> bool:
    """Roughly: ~25% chance if 5K+ followers, ~10% if 1K+, ~3% otherwise (X-era post-2023)."""
    if followers > 5000:
        return rng.random() < 0.25
    if followers > 1000:
        return rng.random() < 0.10
    return rng.random() < 0.03


# ---------------------------------------------------------------------------
# Sampled prompt directives
# ---------------------------------------------------------------------------

NAME_STYLE_DIRECTIVE = {
    "firstname_lastname":    "Plausible firstname + lastname (e.g. 'Alex Chen', 'Maya Reyes', 'Daniel Park'). Pick a culturally varied name pool — not all white American.",
    "firstname_only":        "Just a firstname, capitalized (e.g. 'Mira', 'Theo', 'Sana').",
    "single_word_title":     "A single word that isn't a common firstname — could be a nickname, alias, or noun (e.g. 'Plausible', 'Compass', 'Theo').",
    "lowercase_one_word":    "A single all-lowercase word (e.g. 'vitus', 'tazko', 'noor').",
    "three_plus_words":      "Three or more words, sometimes a phrase or descriptor (e.g. 'Plausibly Deniable', 'Real Time Eric').",
    "with_emoji":            "A name with one or two emojis (e.g. 'Mira ✨', '🌊 noor', 'Theo 🎧').",
    "with_parenthetical":    "Name followed by a parenthetical signal (e.g. 'Alex Chen (e/acc)', 'Maya (she/her)', 'Theo (parody)').",
    "with_digit":            "A name including a digit, often a year or random number (e.g. 'mira97', 'theo_42', 'alex2k').",
    "name_with_role_suffix": "Firstname plus a vertical-bar suffix (e.g. 'Mira | building agents', 'Theo | infra').",
}

HANDLE_STYLE_DIRECTIVE = {
    "letters_only":               "Lowercase letters only, 4-15 chars (e.g. 'achen', 'mirakp', 'theostack').",
    "letters_then_digits":        "Lowercase letters followed by a few digits (e.g. 'mira97', 'theo42', 'achen221').",
    "letters_underscore_letters": "Lowercase letters with one underscore (e.g. 'alex_chen', 'mira_p', 'noor_io').",
    "has_underscore":             "Letters with leading or trailing underscore (e.g. '_alex', 'mira_').",
    "mixed_letters_digits":       "Letters and digits intermixed (e.g. 'a3lex9', 'm1rakp').",
    "underscore_with_digits":     "Letters, underscore, and digits (e.g. 'alex_22', 'mira_97').",
    "garbage_alphanumeric":       "A semi-random alphanumeric string of 7-12 chars, like an auto-generated handle (e.g. 'j8X7zwLk2', 'd29756183').",
}

BIO_SHAPE_DIRECTIVE = {
    "empty":                ("Output an empty string for bio. Just \"\".", 0),
    "role_resume":          ("A short role/affiliation list. Use ABSTRACTED roles, never real company names. E.g. 'PM at fintech. Prev infra. NYC.' or 'Researcher, climate sims.'", 80),
    "tagline_with_projects":("A short tagline followed by a project mention. E.g. 'building voice agents in europe.' or 'designing dev tools that don't make me cry.'", 100),
    "interests_list":       ("A comma-separated list of interests, lowercase, casual. E.g. 'linux, brutalist arch, espresso, my dog'.", 70),
    "one_liner_aphorism":   ("A single short sentence — observation, joke, or aphorism. No mention of work. E.g. 'the only way out is through.'", 50),
    "affiliation_only":     ("A short affiliation only. ABSTRACT — e.g. 'PhD candidate, math.' or 'eng @ a small startup.'", 40),
    "link_stack":           ("4-5 lines, each starting with one emoji and a fake-looking shortened URL (you can use 't.co/abc123' style placeholders). No real URLs.", 130),
    "snarky_quip":          ("A snarky one-liner with attitude. E.g. 'i have opinions about your database migrations.' or 'will moderate your discord for cash.'", 70),
    "normie_intro":         ("Two or three short clauses about non-work identity. E.g. 'girl dad. dog dad. recovering lawyer.' or 'mom of three, runner, loud.'", 70),
    "political_signal":     ("Heart-flag and short slogan. E.g. '🇺🇦 Slava Ukraini.' or '🌹 DSA. NYC tenant org.' Only 1-2 short symbols.", 50),
}

LOCATION_DIRECTIVE = {
    "empty":            "Empty string. Output \"\" for location.",
    "real_us_city":     "A real US city, format 'City, ST'. E.g. 'Chicago, IL' or 'Austin, TX'.",
    "real_world_city":  "A real major world city outside the US. E.g. 'Berlin', 'Lagos', 'Tokyo', 'São Paulo', 'Mumbai', 'Mexico City'.",
    "country_only":     "Just a country name. E.g. 'Australia' or 'Brazil'.",
    "region_only":      "A regional descriptor, not a specific city. E.g. 'Pacific Northwest' or 'East Coast'.",
    "joke":             "A joke or fictional location. E.g. 'Uranus', 'the cloud', 'in your timeline', 'gym'.",
    "vague_abstract":   "A vague abstract place. E.g. 'Earth' or 'the internet' or 'home'.",
    "two_cities_slash": "Two real cities separated by a slash. E.g. 'London / NYC' or 'SF / Tokyo'.",
}


def make_directives(rng: random.Random, archetype: str) -> dict:
    name_style = weighted_pick(rng, NAME_STYLES)
    handle_style = weighted_pick(rng, HANDLE_STYLES)
    bio_shape = weighted_pick(rng, BIO_SHAPES)
    location_dir = weighted_pick(rng, LOCATION_DIRECTIVES)
    pronouns = rng.random() < PRONOUN_PROB

    # Archetype overrides — push brands/news_amplifiers toward expected shapes
    if archetype == "brand":
        name_style = rng.choice(["single_word_title", "three_plus_words"])
        handle_style = rng.choice(["letters_only", "letters_underscore_letters"])
        bio_shape = rng.choice(["tagline_with_projects", "link_stack", "affiliation_only"])
    elif archetype == "news_amplifier":
        bio_shape = rng.choice(["empty", "one_liner_aphorism", "political_signal"])
    elif archetype == "shitposter":
        name_style = rng.choice(["lowercase_one_word", "with_digit", "single_word_title", "with_emoji"])
        handle_style = rng.choice(["garbage_alphanumeric", "letters_then_digits", "letters_only"])
        bio_shape = rng.choice(["snarky_quip", "empty", "one_liner_aphorism"])
    elif archetype == "anon_intellectual":
        name_style = rng.choice(["lowercase_one_word", "single_word_title", "with_parenthetical"])
        bio_shape = rng.choice(["one_liner_aphorism", "empty", "snarky_quip", "interests_list"])

    return {
        "name_style": name_style,
        "handle_style": handle_style,
        "bio_shape": bio_shape,
        "location_directive": location_dir,
        "pronouns": pronouns,
    }


# ---------------------------------------------------------------------------
# LLM prompt
# ---------------------------------------------------------------------------

# Companies to scrub from output — avoid persona looking like a specific real account
COMPANY_BANLIST = {
    "openai", "anthropic", "google", "deepmind", "google deepmind", "meta", "facebook", "x", "twitter",
    "cloudflare", "stripe", "shopify", "amazon", "apple", "microsoft", "tesla", "spacex",
    "github", "gitlab", "vercel", "netlify", "supabase", "neon", "planetscale",
    "mongodb", "snowflake", "databricks", "datadog", "pagerduty", "linear", "notion",
    "figma", "canva", "adobe", "atlassian", "jira", "slack", "discord", "telegram",
    "uber", "lyft", "airbnb", "doordash", "instacart", "zoom", "salesforce",
    "ibm", "intel", "nvidia", "amd", "qualcomm", "cisco", "oracle", "sap",
    "paradigm", "a16z", "andreessen horowitz", "sequoia", "y combinator", "yc",
    "nyt", "new york times", "wapo", "washington post", "bloomberg", "wsj", "financial times",
    "the verge", "techcrunch", "wired", "the atlantic", "the economist",
    "stanford", "mit", "harvard", "berkeley", "princeton", "yale", "oxford", "cambridge",
    "johns hopkins", "carnegie mellon", "cmu", "caltech",
}


def build_prompt(persona_meta: dict, directives: dict) -> str:
    name_style = directives["name_style"]
    handle_style = directives["handle_style"]
    bio_shape = directives["bio_shape"]
    location_dir = directives["location_directive"]

    bio_directive_text, bio_target_len = BIO_SHAPE_DIRECTIVE[bio_shape]

    pronouns_directive = (
        "Include pronouns in name or bio (e.g. '(she/her)', '(he/him)', '(they/them)')."
        if directives["pronouns"]
        else "Do NOT include pronouns."
    )

    return f"""You are generating a Twitter (X) profile for a fictional persona. Output JSON only.

Use the persona context to inform the *vibe* of the profile, but do NOT copy any words from the description. The profile should sound like a real human Twitter user — casual, often abbreviated, often subtly weird.

PERSONA CONTEXT
Type: {persona_meta['title']}
Vibe: {persona_meta['summary']}
Archetype: {persona_meta['archetype']}

OUTPUT REQUIREMENTS
1. "name": {NAME_STYLE_DIRECTIVE[name_style]}
2. "handle": {HANDLE_STYLE_DIRECTIVE[handle_style]} Lowercase only, no @ prefix.
3. "bio": {bio_directive_text} Length target: ~{bio_target_len} characters (can be ±30%, can be empty if shape is empty).
4. "location": {LOCATION_DIRECTIVE[location_dir]}

HARD RULES (violations get the response rejected)
- NO real person names — no celebrities, no public figures, no academics, no founders.
- NO real institutions — no OpenAI, Anthropic, Cloudflare, Stripe, Stanford, NYT, Bloomberg, etc. If the persona implies an employer, abstract it ("AI lab", "fintech", "infra company", "a magazine", "a research lab", "a top-5 university").
- NO words from the persona Type heading verbatim. (E.g. if the type contains "Cryptography Researcher", don't write "cryptographer" or "cryptography".)
- {pronouns_directive}
- Bio must not sound corporate, AI-generated, or like a marketing tagline.
- Bio must not start with phrases like "Welcome to..." or "I help X do Y" — those read as fake.
- Sound like an actual person. Subtle imperfections (lowercase, abbreviations, dropped articles, mild typos) are OK and good.

OUTPUT JSON ONLY (no markdown fences, no commentary):
{{"name": "...", "handle": "...", "bio": "...", "location": "..."}}
"""


def call_deepseek(prompt: str, settings_obj) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=settings_obj.deepseek_api_key, base_url="https://api.deepseek.com/v1")
    resp = client.chat.completions.create(
        model="deepseek-chat", max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_profile_json(text: str) -> dict | None:
    text = text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = JSON_RE.search(text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def clean_profile(profile: dict) -> dict:
    """Final scrub — drop banned company names and stray markdown."""
    out = {}
    for k in ("name", "handle", "bio", "location"):
        v = profile.get(k, "")
        if not isinstance(v, str):
            v = str(v) if v is not None else ""
        # Trim
        v = v.strip()
        # Strip outer quotes if model wrapped them
        if v.startswith('"') and v.endswith('"') and len(v) > 1:
            v = v[1:-1]
        out[k] = v

    # Handle hygiene: lowercase, strip @, allow only [a-z0-9_]
    h = out["handle"].lower().lstrip("@")
    h = re.sub(r"[^a-z0-9_]", "", h)
    out["handle"] = h[:15] if h else ""

    # Bio + location: scrub banned company names (case-insensitive whole-word match)
    for k in ("bio", "location"):
        text = out[k]
        for term in COMPANY_BANLIST:
            text = re.sub(rf"\b{re.escape(term)}\b", "—", text, flags=re.IGNORECASE)
        out[k] = text

    return out


# ---------------------------------------------------------------------------
# Per-persona pipeline
# ---------------------------------------------------------------------------

def load_persona(pid: str) -> dict:
    pdir = PERSONAS_DIR / pid
    title = "Persona"
    summary = ""
    archetype = "generalist"

    p_path = pdir / "persona.md"
    if p_path.exists():
        lines = p_path.read_text().splitlines()
        for i, line in enumerate(lines):
            ls = line.strip()
            if ls.startswith("# Persona") and not title.replace("Persona", "").strip():
                title = ls.replace("# Persona", "").lstrip(" —").strip() or title
            if ls == "## One-line summary":
                for follow in lines[i+1:i+5]:
                    if follow.strip() and not follow.startswith("#"):
                        summary = follow.strip()
                        break
                break

    a_path = pdir / "archetype.json"
    if a_path.exists():
        try:
            archetype = json.loads(a_path.read_text()).get("archetype", archetype)
        except Exception:
            pass

    return {"pid": pid, "title": title, "summary": summary, "archetype": archetype}


def process_one(pid: str, settings_obj, *, force: bool = False) -> dict:
    out_path = PERSONAS_DIR / pid / "profile.json"
    if out_path.exists() and not force:
        return {"pid": pid, "status": "skipped_existing"}

    rng = deterministic_rng(pid + "_profile")
    persona = load_persona(pid)
    directives = make_directives(rng, persona["archetype"])
    prompt = build_prompt(persona, directives)

    profile_text = ""
    parsed = None
    for attempt in range(2):
        try:
            profile_text = call_deepseek(prompt, settings_obj)
            parsed = parse_profile_json(profile_text)
            if parsed and "name" in parsed and "handle" in parsed:
                break
        except Exception as e:
            return {"pid": pid, "status": "error", "error": repr(e)}
    if not parsed:
        return {"pid": pid, "status": "parse_error", "raw": profile_text[:300]}

    cleaned = clean_profile(parsed)

    # Sample numeric fields
    followers = sample_followers(rng, persona["archetype"])
    following = sample_following(rng, followers, persona["archetype"])
    created = sample_created_at(rng)
    statuses = sample_statuses(rng, followers, created)
    verified = sample_verified(rng, followers)

    # Determine avatar path
    avatar_path = WORKSPACE / "data" / "avatars" / f"{pid}.jpg"
    avatar_rel = f"data/avatars/{pid}.jpg" if avatar_path.exists() else None

    profile = {
        "name": cleaned["name"],
        "handle": cleaned["handle"],
        "bio": cleaned["bio"],
        "location": cleaned["location"],
        "followers": followers,
        "following": following,
        "verified": verified,
        "created_at": created.isoformat(),
        "statuses_count": statuses,
        "avatar_path": avatar_rel,
        "_directives": directives,
    }

    out_path.write_text(json.dumps(profile, indent=2))
    return {"pid": pid, "status": "ok", "profile": profile}


# ---------------------------------------------------------------------------
# Discovery + main
# ---------------------------------------------------------------------------

def personas_with_drafts(date: str) -> list[str]:
    out = []
    for fp in sorted(glob.glob(str(ENG_DIR / date / "*.jsonl"))):
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                fr = rec.get("friction") or rec.get("friction_result") or {}
                if rec.get("draft") or rec.get("post_draft") or (isinstance(fr, dict) and fr.get("draft")):
                    out.append(Path(fp).stem)
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-04-30")
    ap.add_argument("--pid")
    ap.add_argument("--pids", help="comma-separated")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    settings_obj = wc_config.settings()
    if not settings_obj.deepseek_api_key:
        print("DEEPSEEK_API_KEY not configured", file=sys.stderr)
        sys.exit(1)

    if args.pid:
        pids = [args.pid]
    elif args.pids:
        pids = [p.strip() for p in args.pids.split(",") if p.strip()]
    else:
        pids = personas_with_drafts(args.date)
    if args.limit:
        pids = pids[: args.limit]

    print(f"Generating profiles for {len(pids)} personas (~$0.0001 each, ~${len(pids)*0.0001:.3f} total)")

    ok = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(process_one, pid, settings_obj, force=args.force): pid for pid in pids}
        done = 0
        for fut in cf.as_completed(futures):
            pid = futures[fut]
            done += 1
            try:
                spec = fut.result()
            except Exception as e:
                spec = {"pid": pid, "status": "thread_error", "error": repr(e)}
            status = spec.get("status", "?")
            if status == "ok":
                ok += 1
                p = spec["profile"]
                print(f"  [{done}/{len(pids)}] {pid}  name={p['name']!r:<28} @{p['handle']:<15} fol={p['followers']:>7}  loc={p['location']!r}")
            else:
                print(f"  [{done}/{len(pids)}] {pid}  STATUS={status}  err={spec.get('error', spec.get('raw',''))[:120]}")

    print(f"\nDone. ok={ok}/{len(pids)}.")


if __name__ == "__main__":
    main()
