"""For each persona in personas_twitter/, if data/avatars/<pid>.jpg exists,
set profile.json.avatar_path so the webapp renders the avatar.

Independent of the two generation runs — they each write profile.json /
JPEG separately and don't know about each other. This patch ties them
together after both runs finish.
"""
from __future__ import annotations

import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
PERSONAS_DIR = WORKSPACE / "personas_twitter"
AVATAR_DIR = WORKSPACE / "data" / "avatars"


def main():
    n_patched = 0
    n_already = 0
    n_no_avatar = 0
    n_no_profile = 0
    for pdir in PERSONAS_DIR.iterdir():
        if not pdir.is_dir():
            continue
        pid = pdir.name
        profile_path = pdir / "profile.json"
        if not profile_path.exists():
            n_no_profile += 1
            continue
        avatar_path = AVATAR_DIR / f"{pid}.jpg"
        if not avatar_path.exists():
            n_no_avatar += 1
            continue
        try:
            profile = json.loads(profile_path.read_text())
        except Exception:
            n_no_profile += 1
            continue
        rel = f"data/avatars/{pid}.jpg"
        if profile.get("avatar_path") == rel:
            n_already += 1
            continue
        profile["avatar_path"] = rel
        profile_path.write_text(json.dumps(profile, indent=2))
        n_patched += 1
    print(f"patched: {n_patched}")
    print(f"already correct: {n_already}")
    print(f"no avatar (default_egg or missing): {n_no_avatar}")
    print(f"no profile.json: {n_no_profile}")


if __name__ == "__main__":
    main()
