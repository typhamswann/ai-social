"""
Rebuild the platform_voice_corpus with the item #7 changes:
  - MIN_FAVORITE_COUNT lowered from 10 to 0 (admit the long_tail band)
  - target_size raised from 2500 to 4000 to absorb the broader pool
  - genre column populated for every row (cheap LLM classifier)

Genre classification is the load-bearing change for stratified retrieval —
without it, the friction step can't ask "show me only `reaction`-shaped
exemplars" and the analyst-aphorism collapse continues.

Two-step run:
  python -m scripts.rebuild_voice_corpus build      # rebuild with new floor
  python -m scripts.rebuild_voice_corpus classify   # populate genre column

Or both at once:
  python -m scripts.rebuild_voice_corpus all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage  # noqa: E402
from world_context.sim import voice_corpus, genres  # noqa: E402

config.load_env()


def cmd_build(args):
    print("Rebuilding voice corpus with item #7 floor=0 + long_tail band…")
    s = voice_corpus.build_corpus(
        target_size=args.target_size,
        max_per_author=args.max_per_author,
        wipe_existing=True,
    )
    print(json.dumps({
        "candidates_pre_dedup": s.candidates_pre_dedup,
        "candidates_post_author_cap": s.candidates_post_author_cap,
        "written": s.written,
        "n_authors": s.n_authors,
        "by_cluster": s.by_cluster,
        "by_band": s.by_band,
        "by_length": s.by_length,
    }, indent=2))


_stats_lock = Lock()
_stats = {"classified": 0, "errors": 0, "by_genre": {}}


def _classify_one(corpus_id: str, body: str, model: str):
    try:
        result = genres.classify_post(body, model=model)
        gid = result.get("genre", "take")
    except Exception as e:
        with _stats_lock:
            _stats["errors"] += 1
        return corpus_id, None, repr(e)[:120]
    with _stats_lock:
        _stats["classified"] += 1
        _stats["by_genre"][gid] = _stats["by_genre"].get(gid, 0) + 1
    return corpus_id, gid, None


def cmd_classify(args):
    print(f"Classifying corpus genres — model={args.model}, "
          f"concurrency={args.concurrency}, redo={args.redo}…")
    with storage.connect(read_only=True) as con:
        if args.redo:
            rows = con.execute(
                "SELECT corpus_id, body FROM platform_voice_corpus "
                "WHERE body IS NOT NULL AND length(body) > 5"
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT corpus_id, body FROM platform_voice_corpus "
                "WHERE body IS NOT NULL AND length(body) > 5 "
                "  AND (genre IS NULL OR genre = '')"
            ).fetchall()
    print(f"  {len(rows):,} rows to classify")
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("  nothing to do.")
        return

    t0 = time.time()
    last = [time.time()]
    results: list[tuple[str, str | None]] = []

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(_classify_one, cid, body, args.model): cid
                   for cid, body in rows}
        for fut in as_completed(futures):
            cid, gid, err = fut.result()
            if gid is not None:
                results.append((cid, gid))
            if time.time() - last[0] > 10:
                done = _stats["classified"] + _stats["errors"]
                rate = done / max(time.time() - t0, 0.1)
                print(f"  [{done:,}/{len(rows):,}] {rate:.1f}/s",
                       flush=True)
                last[0] = time.time()

    # Write back in batches
    with storage.connect() as con:
        for cid, gid in results:
            con.execute(
                "UPDATE platform_voice_corpus SET genre = ? WHERE corpus_id = ?",
                [gid, cid],
            )
        con.commit()

    elapsed = time.time() - t0
    print(f"\n=== DONE — {elapsed:.0f}s ===")
    print(f"  classified: {_stats['classified']:,}")
    print(f"  errors:     {_stats['errors']:,}")
    print(f"  by genre:")
    total = sum(_stats["by_genre"].values()) or 1
    for gid in sorted(_stats["by_genre"], key=lambda k: -_stats["by_genre"][k]):
        n = _stats["by_genre"][gid]
        print(f"    {gid:<22s} {n:>5,}  ({100*n/total:.1f}%)")


def cmd_all(args):
    cmd_build(args)
    print()
    cmd_classify(args)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--target-size", type=int, default=4000)
    b.add_argument("--max-per-author", type=int, default=50)

    c = sub.add_parser("classify")
    c.add_argument("--model", default="claude-haiku-4-5-20251001")
    c.add_argument("--concurrency", type=int, default=12)
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--redo", action="store_true",
                    help="Re-classify rows that already have a genre set")

    a = sub.add_parser("all")
    a.add_argument("--target-size", type=int, default=4000)
    a.add_argument("--max-per-author", type=int, default=50)
    a.add_argument("--model", default="claude-haiku-4-5-20251001")
    a.add_argument("--concurrency", type=int, default=12)
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--redo", action="store_true")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "classify":
        cmd_classify(args)
    elif args.cmd == "all":
        cmd_all(args)


if __name__ == "__main__":
    main()
