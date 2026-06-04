"""CLI to extract training data per call site from engagement run JSONLs.

Usage:
    # Extract all known call sites from the current-prompt cohort allowlist
    python -m scripts.extract_training_data --all --out data/training

    # Extract one call site from a specific cohort
    python -m scripts.extract_training_data \
        --call-site voice_check --cohorts budgeted_v3 \
        --out data/training

    # Override persona dir (default: personas_twitter)
    PERSONA_DIR=personas_twitter python -m scripts.extract_training_data --all
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.eval import training_data as td  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--call-site", choices=list(td.EXTRACTORS),
                    help="Which call site to extract. Omit + use --all to do every one.")
    ap.add_argument("--all", action="store_true",
                    help="Extract every known call site.")
    ap.add_argument("--cohorts", default="",
                    help="Comma-separated cohort labels to include. Default: the "
                         "CURRENT_PROMPT_COHORTS allowlist in training_data.py "
                         "(currently 'budgeted_v3').")
    ap.add_argument("--persona-root", type=Path,
                    default=Path(os.environ.get("PERSONA_DIR", "personas_twitter")))
    ap.add_argument("--out", type=Path, default=Path("data/training"))
    ap.add_argument("--include-pass", action="store_true", default=True,
                    help="Include PASS examples for phase_a_friction (default true).")
    args = ap.parse_args()

    sites: list[str]
    if args.all:
        sites = list(td.EXTRACTORS)
    elif args.call_site:
        sites = [args.call_site]
    else:
        ap.error("Pass either --all or --call-site.")
        return

    allow: set[str] | None = None
    if args.cohorts:
        allow = {s.strip() for s in args.cohorts.split(",") if s.strip()}

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Extraction config:")
    print(f"  persona_root:  {args.persona_root}")
    print(f"  cohorts:       {allow or td.CURRENT_PROMPT_COHORTS}")
    print(f"  out:           {args.out}")
    print()

    discovered = td.discover_cohort_dirs(allow)
    print(f"Discovered {len(discovered)} cohort dir(s):")
    for cdir, sim_date, label in discovered:
        print(f"  {cdir}  (date={sim_date}, label={label})")
    if not discovered:
        print("\n  no cohort dirs match the allowlist — nothing to extract.")
        return
    print()

    for site in sites:
        extractor = td.EXTRACTORS[site]
        kwargs = {"allowlist": allow, "persona_root": args.persona_root}
        if site == "phase_a_friction":
            kwargs["keep_pass"] = args.include_pass
        print(f"=== {site} ===")
        try:
            examples, stats = extractor(**kwargs)
        except Exception as e:
            print(f"  ERR: {type(e).__name__}: {e!r}")
            continue
        out_path = args.out / f"{site}.jsonl"
        td.write_jsonl(examples, out_path)
        print(f"  scanned:         {stats.n_scanned}")
        print(f"  skipped (cohort):{stats.n_skipped_cohort}")
        print(f"  skipped (quality):{stats.n_skipped_quality}")
        print(f"  skipped (dedup): {stats.n_skipped_dedup}")
        print(f"  skipped (no input):{stats.n_skipped_no_input}")
        print(f"  emitted:         {stats.n_emitted}")
        print(f"  written:         {out_path}")
        print()


if __name__ == "__main__":
    main()
