"""
Stage 4 — Posting & engagement loop (master plan §7).

For each item in a persona's outside-world stream OR platform stream, the persona runs
a four-step decision flow:

  1. Triage          — is this even relevant? (cheap model)              ~85% end here
  2. Engagement      — would I upvote / repost / save? (cheap model)
  3. Reply           — would I reply? Default no (cheap, stricter prompt)
  4. Post            — would this make me post a top-level item?         (top-tier model + friction prompt)

The friction prompt (§7.2) is the core anti-doing-bias mechanism: posting is socially
expensive by default; THREE gates must ALL fire to break that presumption.

Voice creep defense (§0.3, three lines):
  1. sample-grounded generation: 5 rotated style samples + ban-list of LLM-isms
  2. voice-check pass: cheap-model dissonance check vs. 10 style samples
  3. lexical audit: deterministic regex over ban list + burstiness check

Modules:
  decisions.py   — the 4-step decision flow per item
  friction.py    — the friction prompt + voice generation + voice-check + ban-list
  calibrate.py   — per-persona engagement rate calibration from real corpus
  run.py         — feed a persona's stream → produce decisions + drafts
"""

__all__ = ["decisions", "friction", "calibrate", "run"]
