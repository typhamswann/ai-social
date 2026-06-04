"""Final report: before/after stats showing the data expansion."""
from world_context import storage
from collections import Counter


# Approximate "before" snapshot from earlier inventory
BEFORE = {
    "sources_active": 473,
    "items_total": 87369,
    "distinct_authors": 17664,
    "by_platform": {
        "twitter": 273, "substack": 67, "reddit": 60, "rss": 21, "github": 16,
        "arxiv": 10, "youtube": 9, "stackexchange": 8, "hn": 5,
        "polymarket": 2, "manifold": 1, "kalshi": 1,
    },
    "items_by_platform": {
        "hn": 44245, "twitter": 34657, "reddit": 3415, "substack": 1228,
        "rss": 1166, "kalshi": 1000, "arxiv": 999, "stackexchange": 196,
        "youtube": 185, "polymarket": 117, "manifold": 100, "github": 61,
    },
}


def main():
    with storage.connect(read_only=True) as con:
        # Sources
        rows = con.execute(
            "SELECT platform, COUNT(*) FROM sources WHERE status='active' GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
        by_platform_after = dict(rows)
        n_sources_after = sum(by_platform_after.values())

        # Items by platform
        rows = con.execute(
            "SELECT s.platform, COUNT(*) FROM items i JOIN sources s USING(source_id) "
            "GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
        items_by_platform_after = dict(rows)
        n_items_after = sum(items_by_platform_after.values())

        # Distinct authors
        n_authors_after = con.execute(
            "SELECT COUNT(DISTINCT author_handle) FROM items WHERE author_handle IS NOT NULL"
        ).fetchone()[0]

        # Cross-platform handles (new table)
        try:
            n_xph = con.execute("SELECT COUNT(*) FROM cross_platform_handles").fetchone()[0]
            n_xph_twitter = con.execute(
                "SELECT COUNT(DISTINCT handle) FROM cross_platform_handles WHERE platform='twitter'"
            ).fetchone()[0]
            xph_by_plat = dict(con.execute(
                "SELECT platform, COUNT(*) FROM cross_platform_handles GROUP BY 1 ORDER BY 2 DESC"
            ).fetchall())
        except Exception:
            n_xph = 0; n_xph_twitter = 0; xph_by_plat = {}

    print("=" * 80)
    print("BEFORE / AFTER — DATA EXPANSION REPORT")
    print("=" * 80)

    print(f"\n  {'METRIC':30s} {'BEFORE':>12s}  {'AFTER':>12s}  {'GAIN':>10s}")
    print(f"  {'-'*30} {'-'*12}  {'-'*12}  {'-'*10}")
    print(f"  {'Sources (active)':30s} {BEFORE['sources_active']:>12,d}  {n_sources_after:>12,d}  {n_sources_after-BEFORE['sources_active']:>+10,d}")
    print(f"  {'Items in store':30s} {BEFORE['items_total']:>12,d}  {n_items_after:>12,d}  {n_items_after-BEFORE['items_total']:>+10,d}")
    print(f"  {'Distinct authors':30s} {BEFORE['distinct_authors']:>12,d}  {n_authors_after:>12,d}  {n_authors_after-BEFORE['distinct_authors']:>+10,d}")
    print(f"  {'Cross-platform handles':30s} {0:>12,d}  {n_xph:>12,d}  {n_xph:>+10,d}")
    print(f"  {'  └─ Twitter handles found':30s} {0:>12,d}  {n_xph_twitter:>12,d}  {n_xph_twitter:>+10,d}")

    print(f"\nSOURCES BY PLATFORM:")
    print(f"  {'platform':18s} {'before':>10s}  {'after':>10s}")
    all_plats = set(BEFORE["by_platform"]) | set(by_platform_after)
    for p in sorted(all_plats, key=lambda x: -by_platform_after.get(x, 0)):
        b = BEFORE["by_platform"].get(p, 0); a = by_platform_after.get(p, 0)
        gain = a - b
        flag = " 🆕" if b == 0 and a > 0 else (f" +{gain}" if gain > 0 else "")
        print(f"  {p:18s} {b:>10,d}  {a:>10,d} {flag}")

    print(f"\nITEMS BY PLATFORM:")
    print(f"  {'platform':18s} {'before':>10s}  {'after':>10s}  {'multiplier':>11s}")
    all_plats = set(BEFORE["items_by_platform"]) | set(items_by_platform_after)
    for p in sorted(all_plats, key=lambda x: -items_by_platform_after.get(x, 0)):
        b = BEFORE["items_by_platform"].get(p, 0); a = items_by_platform_after.get(p, 0)
        mult = f"{a/b:.1f}x" if b > 0 else "🆕"
        print(f"  {p:18s} {b:>10,d}  {a:>10,d}  {mult:>11s}")

    if xph_by_plat:
        print(f"\nCROSS-PLATFORM HANDLES (from Substack /about pages):")
        for p, n in xph_by_plat.items():
            print(f"  {p:14s} {n}")


if __name__ == "__main__":
    main()
