"""Shared plumbing for the meeting pipeline: config, state, locking, logging."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML missing. Activate the venv: source .venv/bin/activate (from the repo root)")

ROOT = Path(__file__).resolve().parent.parent
STAGES = ["audio", "transcribe", "report", "dayone"]

# OBS default recording name, e.g. "2026-01-15 09-30-00". Also tolerates the
# "_2" duplicate suffix and VLC's "-converted" suffix.
STEM_TS = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ _T](\d{2})-(\d{2})-(\d{2})")

log = logging.getLogger("pipeline")


# --------------------------------------------------------------------- config


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "_config" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["root"] = Path(cfg.get("root", ROOT))
    # Resolve every declared path to an absolute Path once, here, so no other
    # module has to think about it.
    cfg["p"] = {k: cfg["root"] / v for k, v in cfg["paths"].items()}
    return cfg


def load_yaml(name: str, default=None):
    path = ROOT / "_config" / name
    if not path.exists():
        return default if default is not None else {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or (default if default is not None else {})


def load_people() -> dict:
    """Merge the hand-authored roster with names the pipeline has learned.

    Two files on purpose: people.yaml is yours to edit and keeps its comments,
    people.learned.yaml is machine-written. Rewriting a commented YAML file
    with safe_dump destroys the comments, so we never write to people.yaml.
    """
    base = load_yaml("people.yaml", {})
    learned = load_yaml("people.learned.yaml", {})
    known = {p["name"] for p in (base.get("people") or [])}
    merged = dict(base)
    merged["people"] = list(base.get("people") or [])
    for entry in (learned.get("people") or []):
        if entry.get("name") not in known:
            merged["people"].append(entry)
            known.add(entry.get("name"))
    merged["unconfirmed"] = sorted(
        {str(u) for u in (base.get("unconfirmed") or [])}
        | {str(u) for u in (learned.get("unconfirmed") or [])}
    )
    return merged


# ---------------------------------------------------------------------- state


class State:
    """state.json wrapper. Tracks which stages each meeting has completed.

    Keyed on the filename stem, which for OBS recordings is a timestamp and so
    already unique. Atomic writes throughout: a killed run must never leave a
    truncated state file, because that would orphan every processed meeting.

    Safe for two processes at once, which is what lets the GPU-bound transcribe
    stage and the quota-bound report stage run in parallel. The naive version -
    hold the whole file in memory, rewrite it wholesale on every done() - makes
    the last writer silently discard everything the other one recorded. So a
    save is a locked read-modify-write that only applies the stems THIS process
    actually wrote (`_dirty`) or dropped (`_deleted`), and leaves every other
    entry as the other process left it. The stages partition cleanly by stem -
    report only touches meetings whose transcribe is already complete, and
    transcribe skips exactly those - so per-stem last-writer-wins is enough.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_name(path.stem + ".lock")
        self._dirty: set[str] = set()
        self._deleted: set[str] = set()
        self._lock_fh = None
        self.data = {"version": 1, "items": {}}
        if path.exists():
            try:
                with open(path, encoding="utf-8") as fh:
                    self.data = json.load(fh)
            except json.JSONDecodeError:
                backup = path.with_suffix(".json.corrupt")
                shutil.copy2(path, backup)
                log.error("state.json unreadable, backed up to %s, starting fresh", backup)
        self.data.setdefault("items", {})

    @contextlib.contextmanager
    def _exclusive(self):
        """Serialise the read-modify-write against the other stage's process."""
        if self._lock_fh is None:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            self._lock_fh = open(self.lock_path, "w")
        fcntl.flock(self._lock_fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lock_fh, fcntl.LOCK_UN)

    def _read_disk(self) -> dict:
        """The file as it stands now, including the other process's writes.

        On an unreadable file this falls back to our own copy rather than to an
        empty one: returning {} here would turn a transient read error into a
        wipe of every meeting on the next write.
        """
        if not self.path.exists():
            return {"version": 1, "items": {}}
        try:
            with open(self.path, encoding="utf-8") as fh:
                disk = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            log.error("state.json unreadable during save (%s); keeping our copy", exc)
            return {"version": self.data.get("version", 1),
                    "items": dict(self.data["items"])}
        disk.setdefault("items", {})
        return disk

    def mark(self, stem: str) -> None:
        """Claim a stem so the next save writes our version of it.

        Needed when a caller mutates the dict get() handed back and only saves
        later - audio.py records source_name before conversion starts.
        """
        self._dirty.add(stem)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._exclusive():
            merged = self._read_disk()
            items = merged.setdefault("items", {})
            for stem in self._dirty:
                if stem in self.data["items"]:
                    items[stem] = self.data["items"][stem]
            for stem in self._deleted:
                items.pop(stem, None)

            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(merged, fh, indent=2, ensure_ascii=False)
                os.replace(tmp, self.path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise

            # Adopt the merged view so this process sees the other's progress.
            # Entries we are still holding open are left alone, and the dict
            # itself is mutated rather than rebound because callers iterate it.
            mine = self.data["items"]
            for stem, item in items.items():
                if stem not in self._dirty:
                    mine[stem] = item
            for stem in [s for s in mine if s not in items]:
                mine.pop(stem)
            self.data["version"] = merged.get("version", 1)
            self._dirty.clear()
            self._deleted.clear()

    def get(self, stem: str) -> dict:
        return self.data["items"].setdefault(
            stem,
            {
                "stem": stem,
                "source_name": None,
                "size": None,
                "completed": [],
                "meeting_start": None,
                "duration_s": None,
                "language": None,
                "speakers": None,
                "error": None,
                "retries": 0,
                "history": [],
            },
        )

    def done(self, stem: str, stage: str, seconds: float | None = None, **fields) -> None:
        item = self.get(stem)
        if stage not in item["completed"]:
            item["completed"].append(stage)
        item["error"] = None
        item["history"].append(
            {"stage": stage, "at": now_iso(), "seconds": round(seconds, 1) if seconds else None}
        )
        item.update(fields)
        self._dirty.add(stem)
        self.save()

    def fail(self, stem: str, stage: str, message: str) -> None:
        item = self.get(stem)
        item["error"] = {"stage": stage, "message": str(message)[:2000], "at": now_iso()}
        item["retries"] = item.get("retries", 0) + 1
        self._dirty.add(stem)
        self.save()

    def has(self, stem: str, stage: str) -> bool:
        return stage in self.get(stem).get("completed", [])

    def forget(self, stem: str) -> None:
        self.data["items"].pop(stem, None)
        self._deleted.add(stem)
        self._dirty.discard(stem)
        self.save()

    def items(self):
        return self.data["items"]


# --------------------------------------------------------------------- locking


@contextlib.contextmanager
def exit_on_signal():
    """Turn SIGTERM/SIGHUP into SystemExit so cleanup handlers still run.

    The default disposition kills the process outright and skips every finally
    block, which is how lock files get left behind.
    """
    import signal

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        with contextlib.suppress(ValueError, OSError):
            previous[sig] = signal.signal(
                sig, lambda s, _f: sys.exit(f"terminated by signal {s}"))
    try:
        yield
    finally:
        for sig, handler in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)


@contextlib.contextmanager
def stage_lock(lock_path: Path):
    """Hold one stage's lock. Yields True if we got it, False if it is held.

    Per stage rather than per run: transcribe is GPU-bound and report is
    quota-bound, so the two may run at once, but never two of the same stage -
    two transcribes would fight over 4.3 GB of VRAM, and two reports would race
    each other through the same account limit.

    The lock is the flock, not the file: the kernel drops it when the process
    dies, so a leftover lock file after a kill does NOT block the next run. It
    is removed on the way out only so a stale one isn't mistaken for a stuck run.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        yield False
        return
    fh.write(f"{os.getpid()} {now_iso()}\n")
    fh.flush()
    try:
        yield True
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
            lock_path.unlink(missing_ok=True)


# --------------------------------------------------------------------- helpers


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def setup_logging(cfg: dict, verbose: bool = False) -> Path:
    logdir = cfg["p"]["state"] / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    logfile = logdir / f"run-{stamp}.log"

    level = logging.DEBUG if verbose else getattr(
        logging, str(cfg.get("logging", {}).get("level", "INFO")).upper(), logging.INFO
    )
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()

    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(level)
    log.addHandler(fh)
    log.addHandler(sh)

    keep = int(cfg.get("logging", {}).get("keep_runs", 60))
    old = sorted(logdir.glob("run-*.log"))[:-keep] if keep else []
    for f in old:
        with contextlib.suppress(OSError):
            f.unlink()
    return logfile


def exhausted(cfg: dict, state, stem: str, force: bool = False) -> bool:
    """True when a meeting has failed too often to keep retrying it.

    Nothing consulted the `retries` counter before, so a permanently broken file
    - an aborted recording that converts to an undecodable mp3, say - was
    retried on every pass forever. Harmless while a queue was draining, a
    traceback a minute once it had.

    A floodgate, not a verdict: the entry keeps its error and stays visible in
    --status, and `force` ignores the cap so a fix can be re-tried deliberately.
    """
    cap = cfg.get("max_retries")
    if force or not cap:
        return False
    return int(state.get(stem).get("retries", 0)) >= int(cap)


def stem_of(path: Path) -> str:
    """Filename stem, with VLC's '-converted' suffix stripped so a file
    converted by hand and one converted by the pipeline share an identity."""
    return re.sub(r"-converted$", "", path.stem)


def meeting_start(stem: str, fallback: Path | None = None) -> dt.datetime | None:
    """Meeting start time, from the OBS filename. Falls back to file mtime."""
    m = STEM_TS.search(stem)
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        try:
            return dt.datetime(y, mo, d, h, mi, s)
        except ValueError:
            pass
    if fallback and fallback.exists():
        return dt.datetime.fromtimestamp(fallback.stat().st_mtime)
    return None


def run_cmd(cmd: list[str], timeout: int | None = None, **kw) -> subprocess.CompletedProcess:
    # Truncated: the report stage passes a whole transcript as one argument,
    # and logging it verbatim on every meeting bloats _state/logs for nothing.
    rendered = " ".join(str(c) for c in cmd)
    if len(rendered) > 2000:
        rendered = f"{rendered[:2000]}... [{len(rendered)} chars total]"
    log.debug("exec: %s", rendered)
    return subprocess.run(
        [str(c) for c in cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        **kw,
    )


def require(binary: str, hint: str) -> None:
    if shutil.which(binary) is None:
        sys.exit(f"'{binary}' not found on PATH. {hint}")


def media_duration(path: Path) -> float | None:
    """Duration in seconds via ffprobe."""
    r = run_cmd(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path]
    )
    try:
        return float(r.stdout.strip())
    except (ValueError, AttributeError):
        return None


def gpu_busy(cfg: dict) -> str | None:
    """Return a reason string if the GPU is too busy to transcribe, else None.

    The card is shared with the Windows desktop, so this keeps the pipeline
    from fighting the user for it.
    """
    gcfg = cfg.get("gpu", {})
    if not gcfg.get("defer_if_busy", True):
        return None
    if shutil.which("nvidia-smi") is None:
        return None
    r = run_cmd([
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        util, used, total = (int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(","))
    except ValueError:
        return None
    free = total - used
    if util > int(gcfg.get("max_utilisation_pct", 25)):
        return f"GPU at {util}% utilisation"
    if free < int(gcfg.get("min_free_vram_mb", 2600)):
        return f"only {free} MiB VRAM free"
    return None


def human(seconds: float | None) -> str:
    if not seconds:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def slugify(text: str, maxlen: int = 60) -> str:
    """Filesystem-safe slug, truncated on a word boundary.

    Punctuation becomes a separator rather than vanishing, so
    "Alpha/Beta" does not collapse into one run-on word.
    """
    text = re.sub(r"[^\w\s-]+", " ", text, flags=re.UNICODE)
    words = [w for w in re.split(r"[\s_-]+", text) if w]
    out: list[str] = []
    for w in words:
        candidate = "-".join([*out, w])
        if out and len(candidate) > maxlen:
            break
        out.append(w)
        if len("-".join(out)) >= maxlen:
            break
    return "-".join(out)[:maxlen].strip("-")
