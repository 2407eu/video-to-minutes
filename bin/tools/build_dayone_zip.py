#!/usr/bin/env python3
"""Build a Day One importable zip from the diary logs in 5_log/.

Day One has no Windows CLI and no public write API, so the only automated route
in is Settings -> Import with a JSON zip. The schema dates from the Day One 2
era, so VALIDATE WITH A SINGLE ENTRY FIRST:

    python3 build_dayone_zip.py --limit 1 --out test.zip

Import that, check the date, timezone, tags and Markdown rendering, and only
then build the full batch.

Usage:
    python3 build_dayone_zip.py [--since 2026-01-01] [--limit N] [--out FILE]
                               [--tag TAG] [--journal NAME] [--dry-run]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import uuid
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib  # noqa: E402

LOG_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})_log\.md$")


def entry_datetime(path: Path, tz: ZoneInfo) -> dt.datetime:
    """Entry timestamp from the filename; falls back to file mtime."""
    m = LOG_NAME.match(path.name)
    if m:
        y, mo, d, h, mi = (int(x) for x in m.groups())
        return dt.datetime(y, mo, d, h, mi, tzinfo=tz)
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=tz)


def strip_frontmatter(text: str) -> tuple[str, list[str]]:
    """Return (body, tags). Day One takes tags as a field, not inline."""
    tags: list[str] = []
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm, text = parts[1], parts[2]
            m = re.search(r"^tags:\s*\[(.*?)\]", fm, re.MULTILINE | re.DOTALL)
            if m:
                tags = [t.strip().strip("\"'") for t in m.group(1).split(",") if t.strip()]
    return text.strip(), tags


def build_entry(path: Path, tz: ZoneInfo, extra_tags: list[str]) -> dict:
    when = entry_datetime(path, tz)
    body, tags = strip_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
    return {
        "uuid": uuid.uuid4().hex.upper(),
        "creationDate": when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modifiedDate": when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "creationDevice": "PC",
        "creationDeviceType": "Windows",
        "creationOSName": "Windows",
        "timeZone": str(tz),
        "starred": False,
        "isAllDay": False,
        "isPinned": False,
        "text": body,
        "tags": sorted(set(tags + extra_tags)),
    }


def main() -> int:
    cfg = lib.load_config()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="only logs on/after this date (YYYY-MM-DD)")
    ap.add_argument("--until", help="only logs on/before this date (YYYY-MM-DD)")
    ap.add_argument("--limit", type=int, help="cap the number of entries")
    ap.add_argument("--out", help="output zip (default: 5_log/dayone_import.zip)")
    ap.add_argument("--tag", action="append", default=[], help="extra tag, repeatable")
    ap.add_argument("--tz", default="Europe/Berlin", help="timezone for entry dates")
    ap.add_argument("--journal", default="Journal", help="basename inside the zip")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tz = ZoneInfo(args.tz)
    logs = sorted(cfg["p"]["logs"].glob("*_log.md"))
    if not logs:
        print("No *_log.md files in 5_log/ - run the report stage first.")
        return 1

    def in_range(p: Path) -> bool:
        d = entry_datetime(p, tz).date()
        if args.since and d < dt.date.fromisoformat(args.since):
            return False
        if args.until and d > dt.date.fromisoformat(args.until):
            return False
        return True

    logs = [p for p in logs if in_range(p)]
    if args.limit:
        logs = logs[:args.limit]
    if not logs:
        print("No logs matched the filters.")
        return 1

    entries = [build_entry(p, tz, args.tag) for p in logs]
    doc = {"metadata": {"version": "1.0"}, "entries": entries}

    out = Path(args.out) if args.out else cfg["p"]["logs"] / "dayone_import.zip"
    print(f"{len(entries)} entr{'y' if len(entries) == 1 else 'ies'}: "
          f"{entries[0]['creationDate'][:10]} .. {entries[-1]['creationDate'][:10]}")
    if args.dry_run:
        print(json.dumps(entries[0], indent=2, ensure_ascii=False)[:1200])
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{args.journal}.json", json.dumps(doc, indent=1, ensure_ascii=False))
    print(f"\nWrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    print("Import: Day One -> Settings -> Import -> JSON zip")
    if len(entries) > 1:
        print("If you have not validated the schema yet, do a --limit 1 zip first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
