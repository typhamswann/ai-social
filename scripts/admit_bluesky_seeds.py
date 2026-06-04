"""Admit a hand-curated seed of Bluesky accounts spanning our topical clusters.

Bluesky migrants from Twitter — researchers, journalists, scientists, contrarian
voices, etc. We start with ~80 hand-picked accounts and expand later via following
graphs (requires auth, deferred).
"""
import json
from world_context import storage
from world_context.config import FRESHNESS_TARGET_H

# (handle, cluster) — handles are bsky.social or custom-domain.
SEEDS = [
    # AI/ML
    ("karpathy.bsky.social", "ai_ml"),
    ("nielsr.bsky.social", "ai_ml"),  # HF researcher
    ("emily.cardew.dev", "ai_ml"),
    ("colin-fraser.net", "ai_ml"),
    ("dmonett.bsky.social", "ai_ml"),
    ("emilybender.bsky.social", "ai_ml"),
    ("timnitgebru.bsky.social", "ai_ml"),
    ("abebab.bsky.social", "ai_ml"),
    ("emaadmanzoor.bsky.social", "ai_ml"),
    ("ajeya.bsky.social", "ai_ml"),
    # Software / dev
    ("simonwillison.net", "software_eng"),
    ("dhh.bsky.social", "software_eng"),
    ("antirez.bsky.social", "software_eng"),
    ("brendangregg.bsky.social", "software_eng"),
    ("jakevdp.bsky.social", "software_eng"),
    ("hynek.me", "software_eng"),
    ("kaleidawave.bsky.social", "software_eng"),
    ("tef.bsky.social", "software_eng"),
    # Hard science
    ("astrokatie.com", "hard_science"),  # Katie Mack
    ("kjhealy.co", "hard_science"),
    ("jonathonmsmith.bsky.social", "hard_science"),
    ("hannahritchie.bsky.social", "hard_science"),
    ("abekohen.bsky.social", "hard_science"),
    ("riemannium.bsky.social", "hard_science"),
    # Markets / macro
    ("matt.levine.bsky.social", "markets_macro"),  # might not exist; benign if 404
    ("noahpinion.bsky.social", "markets_macro"),
    ("byrnehobart.bsky.social", "markets_macro"),
    ("krugman.bsky.social", "markets_macro"),
    ("tylercowen.bsky.social", "markets_macro"),
    ("zaidjilani.bsky.social", "markets_macro"),
    ("doomberg.bsky.social", "markets_macro"),
    # Geopolitics
    ("anneapplebaum.bsky.social", "geopolitics"),
    ("georgesmonbiot.bsky.social", "geopolitics"),
    ("kim.dozier.bsky.social", "geopolitics"),
    ("kateklonick.com", "geopolitics"),
    ("anandwrites.bsky.social", "geopolitics"),
    # Niche professional
    ("balajis.bsky.social", "niche_professional"),
    ("robinhanson.bsky.social", "weird_contrarian"),
    ("lawprofblog.bsky.social", "niche_professional"),
    ("emergencylaw.bsky.social", "niche_professional"),
    # Health / longevity
    ("erictopol.bsky.social", "health_longevity"),
    ("peterattia.bsky.social", "health_longevity"),
    ("akhilesh-pillalamarri.bsky.social", "health_longevity"),
    # Weird / contrarian / philosophy
    ("yudkowsky.bsky.social", "weird_contrarian"),
    ("sashachapin.bsky.social", "weird_contrarian"),
    ("zvi.bsky.social", "weird_contrarian"),
    ("freddiedeboer.bsky.social", "weird_contrarian"),
    ("edzitron.bsky.social", "weird_contrarian"),
    # Pop culture / journalism
    ("caseyjohnston.bsky.social", "pop_culture"),
    ("maxread.bsky.social", "pop_culture"),
    ("annehelen.bsky.social", "pop_culture"),
    ("garbageday.email", "pop_culture"),
    ("ryanbroderick.bsky.social", "pop_culture"),
    ("ezklein.bsky.social", "geopolitics"),
    ("derek.thompson.bsky.social", "markets_macro"),
    # Hobbies / niche
    ("paulgraham.bsky.social", "software_eng"),
    ("patio11.bsky.social", "markets_macro"),
    ("jasoncrawford.org", "hard_science"),  # progress studies
    ("rootsofprogress.bsky.social", "hard_science"),
    # Long-tail Twitter migrants known for thoughtful posts
    ("johnmyles.bsky.social", "ai_ml"),
    ("thezvi.bsky.social", "weird_contrarian"),
    ("scottaaronson.bsky.social", "hard_science"),
    ("terrytao.bsky.social", "hard_science"),
    ("spr.bsky.social", "weird_contrarian"),  # slatestarcodex
    ("spencergreenberg.bsky.social", "weird_contrarian"),
    ("vitalik.eth.bsky.social", "markets_macro"),
    ("naval.bsky.social", "weird_contrarian"),
    ("garrytan.bsky.social", "software_eng"),
    ("levie.bsky.social", "software_eng"),
    ("benthompson.bsky.social", "markets_macro"),
    ("statosaurus.bsky.social", "markets_macro"),
    # Curated tech-twitter migrants
    ("jackclarksf.bsky.social", "ai_ml"),
    ("billackman.bsky.social", "markets_macro"),
    ("zitron.com", "weird_contrarian"),
    ("paul.kedrosky.com", "markets_macro"),
    ("nathanlambert.bsky.social", "ai_ml"),
    ("clemmer.bsky.social", "ai_ml"),  # huggingface CEO
]

print(f"Admitting {len(SEEDS)} Bluesky seed accounts")

with storage.connect(read_only=True) as con:
    existing = {r[0] for r in con.execute(
        "SELECT source_id FROM sources WHERE platform='bluesky'"
    ).fetchall()}

with storage.connect() as con:
    n_new = 0
    for handle, cluster in SEEDS:
        sid = f"bluesky:{handle}"
        if sid in existing:
            continue
        record = {
            "source_id": sid,
            "platform": "bluesky",
            "native_handle": handle,
            "display_name": f"@{handle}",
            "topical_cluster": cluster,
            "is_primary": False,
            "audience_size": -1,
            "discovery_path": json.dumps({"strategy": "seed", "notes": "tech-cluster Bluesky migrants"}),
            "ingest_config": json.dumps({}),
            "freshness_target_h": FRESHNESS_TARGET_H.get("bluesky", 2),
            "status": "active",
            "tweet_role": "external_social",
        }
        storage.upsert_source(con, record)
        n_new += 1
    con.commit()
print(f"Inserted {n_new} new Bluesky sources (existing: {len(existing)})")
