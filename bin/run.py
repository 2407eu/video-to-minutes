#!/usr/bin/env python3
"""Meeting pipeline orchestrator.

  1_inbox (video) -> 2_outbox (mp3) -> 3_transcripts -> 4_minutes + 5_log

Nothing is processed unless you put it in the inbox. Every stage is idempotent
and resumable: a killed run picks up where it stopped.

    ./run.py                          # all stages, everything pending
    ./run.py --stage audio --limit 1  # convert one file and stop
    ./run.py --only '2026-01-15*'     # just that meeting
    ./run.py --status                 # what is where
    ./run.py --forget '2026-01-15*'   # drop intermediates, keep the note
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "stages"))

import lib  # noqa: E402
from lib import log  # noqa: E402


# ------------------------------------------------------------------ retention


def forget(cfg: dict, state: lib.State, stem: str, dry: bool = False) -> None:
    """Delete a meeting's intermediates and state entry, keeping note and log.

    Trade-off: once forgotten, the meeting cannot be re-processed with a better
    model or a fixed glossary without re-converting from the original on X:.
    """
    targets = [cfg["p"]["outbox"] / f"{stem}.mp3"]
    targets += list(cfg["p"]["transcripts"].glob(f"{stem}.*"))
    item = state.get(stem)
    if item.get("source_name"):
        targets.append(cfg["p"]["archive"] / item["source_name"])

    for t in targets:
        if t.exists():
            log.info("forget: %s %s", "would remove" if dry else "removing", t.name)
            if not dry:
                t.unlink(missing_ok=True)
    if not dry:
        state.forget(stem)


def apply_retention(cfg: dict, state: lib.State, dry: bool = False) -> int:
    import datetime as dt

    days = cfg.get("retention", {}).get("retain_days")
    if days is None:
        return 0
    cutoff = dt.datetime.now().astimezone() - dt.timedelta(days=int(days))
    n = 0
    for stem, item in list(state.items().items()):
        if "report" not in item.get("completed", []):
            continue
        stamps = [h["at"] for h in item.get("history", []) if h.get("stage") == "report"]
        if not stamps:
            continue
        if dt.datetime.fromisoformat(stamps[-1]) < cutoff:
            log.info("retention: %s is older than %s days", stem, days)
            forget(cfg, state, stem, dry=dry)
            n += 1
    return n


# --------------------------------------------------------------------- rename


def rename_speakers(cfg: dict, state: lib.State, matcher) -> int:
    """Re-render transcripts using confirmed names from the .speakers.yaml sidecars."""
    import json

    import transcribe as tstage
    import yaml

    n = 0
    for sidecar in sorted(cfg["p"]["transcripts"].glob("*.speakers.yaml")):
        stem = sidecar.name[: -len(".speakers.yaml")]
        if matcher and not matcher(stem):
            continue
        names = (yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}).get("names") or {}
        mapping = {k: v for k, v in names.items() if v}
        if not mapping:
            continue
        tjson = cfg["p"]["transcripts"] / f"{stem}.json"
        if not tjson.exists():
            continue
        data = json.loads(tjson.read_text(encoding="utf-8"))
        changed = 0
        for seg in data["segments"]:
            if seg.get("speaker") in mapping:
                seg["speaker"] = mapping[seg["speaker"]]
                changed += 1
        if not changed:
            continue
        tstage.write_outputs(cfg, stem, data.get("language", "unknown"),
                             data["segments"], data.get("duration_s"),
                             data.get("engine", "unknown"))
        log.info("rename: %s - relabelled %d segments (%s)", stem, changed,
                 ", ".join(f"{k}->{v}" for k, v in mapping.items()))
        n += 1
    return n


# ---------------------------------------------------------------------- status


def show_status(cfg: dict, state: lib.State) -> None:
    inbox = [p for p in cfg["p"]["inbox"].iterdir()
             if p.is_file() and p.suffix.lower() in set(cfg["audio"]["extensions"])] \
        if cfg["p"]["inbox"].exists() else []
    print(f"inbox        {len(inbox)} video file(s) waiting")
    print(f"outbox       {len(list(cfg['p']['outbox'].glob('*.mp3')))} mp3")
    print(f"transcripts  {len(list(cfg['p']['transcripts'].glob('*.json')))}")
    print(f"notes        {len(list(cfg['p']['vault_meetings'].glob('*.md')))}")
    print(f"logs         {len(list(cfg['p']['logs'].glob('*_log.md')))}")

    items = state.items()
    if not items:
        print("\nNo tracked meetings yet.")
        return

    errors = {k: v for k, v in items.items() if v.get("error")}
    print(f"\ntracked: {len(items)}   errors: {len(errors)}")
    print(f"\n{'meeting':<26} {'stages':<26} {'lang':<6} {'length':<8} speakers")
    print("-" * 92)
    for stem in sorted(items):
        it = items[stem]
        done = ",".join(it.get("completed", [])) or "-"
        spk = it.get("speakers") or []
        spk_s = ", ".join(str(s) for s in spk[:4]) if spk else "-"
        lang = it.get("language") or "-"
        lang = "-" if lang == "unknown" else str(lang)[:6]
        print(f"{stem:<26} {done:<26} {lang:<6} "
              f"{lib.human(it.get('duration_s')):<8} {spk_s}")
    for stem, it in errors.items():
        e = it["error"]
        print(f"\n! {stem} failed at {e['stage']} (retries {it.get('retries', 0)})\n  {e['message'][:300]}")


# ------------------------------------------------------------------------ main


def main() -> int:
    cfg = lib.load_config()

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["all", *lib.STAGES], help="run only this stage")
    ap.add_argument("--only", metavar="GLOB",
                    help="restrict to meetings whose name matches, e.g. '2026-03-*'")
    ap.add_argument("--limit", type=int, metavar="N", help="process at most N per stage")
    ap.add_argument("--force", action="store_true", help="redo work already marked complete")
    ap.add_argument("--dry-run", action="store_true", help="report actions, change nothing")
    ap.add_argument("--lang", help="override language detection (e.g. de, en)")
    ap.add_argument("--rename", action="store_true",
                    help="re-render transcripts from confirmed .speakers.yaml names")
    ap.add_argument("--status", action="store_true", help="show pipeline state and exit")
    ap.add_argument("--forget", metavar="GLOB",
                    help="delete intermediates + state for matching meetings, keep notes")
    ap.add_argument("--forget-all-processed", action="store_true",
                    help="forget every meeting that has reached the report stage")
    ap.add_argument("--no-retention", action="store_true",
                    help="skip the automatic retention sweep")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logfile = lib.setup_logging(cfg, args.verbose)
    state = lib.State(cfg["p"]["state"] / "state.json")

    if args.status:
        show_status(cfg, state)
        return 0

    matcher = (lambda s: fnmatch.fnmatch(s, args.only)) if args.only else None

    wanted = lib.STAGES if args.stage == "all" else [args.stage]
    # Maintenance rewrites transcripts and drops state entries wholesale, so it
    # wants the pipeline to itself rather than a single stage's lock.
    maintenance = bool(args.forget or args.forget_all_processed or args.rename)
    needed = [s for s in (lib.STAGES if maintenance else wanted) if s != "dayone"]

    with lib.exit_on_signal(), contextlib.ExitStack() as stack:
        held = {s: stack.enter_context(
            lib.stage_lock(cfg["p"]["state"] / f"run.{s}.lock")) for s in needed}
        busy = [s for s, ok in held.items() if not ok]
        if busy:
            # Not an error: the whole point of per-stage locks is that an hourly
            # `--stage all` can still do reports while a long transcribe runs.
            log.info("skipping %s - already running in another process",
                     ", ".join(busy))
        if not any(held.values()):
            log.info("nothing to do: every requested stage is already running")
            return 0
        if maintenance and busy:
            sys.exit(f"cannot run maintenance while {', '.join(busy)} is in progress")

        if args.forget or args.forget_all_processed:
            if args.forget_all_processed:
                stems = [s for s, i in state.items().items()
                         if "report" in i.get("completed", [])]
            else:
                stems = [s for s in state.items() if fnmatch.fnmatch(s, args.forget)]
            if not stems:
                log.info("forget: nothing matched")
                return 0
            for stem in stems:
                forget(cfg, state, stem, dry=args.dry_run)
            log.info("forget: %d meeting(s)%s", len(stems), " (dry run)" if args.dry_run else "")
            return 0

        if args.rename:
            n = rename_speakers(cfg, state, matcher)
            log.info("rename: %d transcript(s) updated", n)
            return 0

        import audio
        import report
        import transcribe

        stages = [s for s in wanted if held.get(s)]
        common = dict(only=matcher, limit=args.limit, force=args.force, dry=args.dry_run)
        total = 0

        if "audio" in stages:
            total += audio.run(cfg, state, **common)
        if "transcribe" in stages:
            total += transcribe.run(cfg, state, lang=args.lang, **common)
        if "report" in stages:
            total += report.run(cfg, state, **common)
        if "dayone" in wanted:
            # The zip is a manual import step, so building it on every scheduled
            # run would be noise. Left to the tool; see --help.
            log.debug("dayone: build with bin/tools/build_dayone_zip.py")

        # Gated on the report lock because everything retention deletes belongs
        # to a report-complete meeting, which is precisely what the transcribe
        # process never touches. Running it from both would be a double delete.
        if not args.no_retention and not args.dry_run and held.get("report"):
            apply_retention(cfg, state)

        errors = sum(1 for i in state.items().values() if i.get("error"))
        log.info("done: %d item(s) processed%s", total,
                 f", {errors} in error state (see --status)" if errors else "")
        log.debug("log: %s", logfile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
