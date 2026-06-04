"""Admit a hand-curated seed of Mastodon accounts spanning topical clusters.

Format: native_handle = "<localpart>@<instance>"
"""
import json
from world_context import storage
from world_context.config import FRESHNESS_TARGET_H

SEEDS = [
    # AI/ML
    ("MITRE@infosec.exchange", "ai_ml"),
    ("simon@simonwillison.net", "ai_ml"),  # may not exist on Mastodon directly
    ("clive@mastodon.social", "ai_ml"),
    ("emily@dair-community.social", "ai_ml"),
    ("emilymbender@dair-community.social", "ai_ml"),
    ("timnitGebru@dair-community.social", "ai_ml"),
    ("mer__edith@mastodon.world", "ai_ml"),
    # Software / dev
    ("kde@floss.social", "software_eng"),
    ("debian@floss.social", "software_eng"),
    ("Rich_Harris@mastodon.social", "software_eng"),  # Svelte
    ("hipsterelectron@mastodon.social", "software_eng"),
    ("steveklabnik@hachyderm.io", "software_eng"),
    ("solarbird@hachyderm.io", "software_eng"),
    ("mike@social.dev", "software_eng"),
    ("ariadne@mastodon.social", "software_eng"),
    ("aral@mastodon.ar.al", "software_eng"),
    ("tomayac@toot.cafe", "software_eng"),
    ("jwz@jwz.org", "software_eng"),
    ("mjg59@nondeterministic.computer", "software_eng"),
    # Hard science
    ("benbgolub@mastodon.social", "hard_science"),
    ("Edent@mastodon.social", "hard_science"),
    ("AstroKatie@mastodon.social", "hard_science"),
    ("tsarinaTess@aus.social", "hard_science"),
    ("davidho@m.dho.fyi", "hard_science"),
    ("AKipling@mathstodon.xyz", "hard_science"),
    ("johnbaez@mathstodon.xyz", "hard_science"),
    ("johncarlosbaez@mathstodon.xyz", "hard_science"),
    ("11011110@mathstodon.xyz", "hard_science"),  # David Eppstein
    ("StephenWolfram@mathstodon.xyz", "hard_science"),
    # Markets / macro
    ("matthewdenicola@masto.ai", "markets_macro"),
    # Geopolitics / journalism
    ("anneapplebaum@journa.host", "geopolitics"),
    ("ProfTimwu@mastodon.social", "geopolitics"),
    ("emptywheel@mastodon.social", "geopolitics"),
    # Niche professional
    ("kateklonick@journa.host", "niche_professional"),
    ("eshkin@infosec.exchange", "niche_professional"),
    ("briankrebs@infosec.exchange", "niche_professional"),
    ("GossiTheDog@cyberplace.social", "niche_professional"),
    # Health / science
    ("erictopol@mastodon.social", "health_longevity"),
    ("acuilty@masto.ai", "health_longevity"),
    # Weird / contrarian / philosophy
    ("dthompson@mas.to", "weird_contrarian"),
    ("Yudkowsky@mathstodon.xyz", "weird_contrarian"),
    # Tech industry / commentary
    ("pluralistic@mamot.fr", "weird_contrarian"),  # Cory Doctorow
    ("dangillmor@mastodon.social", "geopolitics"),
    ("mike@mastodon.social", "software_eng"),
    ("jenniferplusplus@hachyderm.io", "software_eng"),
    ("dansup@mastodon.social", "software_eng"),  # Pixelfed
    ("SwiftOnSecurity@infosec.exchange", "software_eng"),
    # Long-form / culture
    ("MarianneB@mastodon.social", "pop_culture"),
    ("xeniag@mastodon.social", "pop_culture"),
    ("garbageday@mas.to", "pop_culture"),
    # Hobbies
    ("bee@mastodon.social", "hobbies_crafts"),
    ("photographer@mastodon.art", "hobbies_crafts"),
]

print(f"Admitting {len(SEEDS)} Mastodon seed accounts")

with storage.connect(read_only=True) as con:
    existing = {r[0] for r in con.execute(
        "SELECT source_id FROM sources WHERE platform='mastodon'"
    ).fetchall()}

with storage.connect() as con:
    n_new = 0
    for handle, cluster in SEEDS:
        sid = f"mastodon:{handle}"
        if sid in existing:
            continue
        record = {
            "source_id": sid,
            "platform": "mastodon",
            "native_handle": handle,
            "display_name": f"@{handle}",
            "topical_cluster": cluster,
            "is_primary": False,
            "audience_size": -1,
            "discovery_path": json.dumps({"strategy": "seed", "notes": "tech-cluster Mastodon accounts"}),
            "ingest_config": json.dumps({}),
            "freshness_target_h": 6,
            "status": "active",
            "tweet_role": "external_social",
        }
        storage.upsert_source(con, record)
        n_new += 1
    con.commit()
print(f"Inserted {n_new} new Mastodon sources (existing: {len(existing)})")
