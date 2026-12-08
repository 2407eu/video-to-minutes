"""Stage 1 - video -> MP3.

ffmpeg rather than VLC: batchable, exact codec control, real exit codes, no GUI.
Output is mono 16 kHz, which is what Whisper resamples to internally anyway and
is ~4x smaller than VLC's 128 kbps joint-stereo default.
"""

from __future__ import annotations

import time
from pathlib import Path

import lib
from lib import log


def discover(cfg: dict) -> list[Path]:
    exts = {e.lower() for e in cfg["audio"]["extensions"]}
    inbox = cfg["p"]["inbox"]
    return sorted(
        p for p in inbox.iterdir()
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")
    )


def convert(cfg: dict, src: Path, dest: Path) -> None:
    a = cfg["audio"]
    tmp = dest.with_suffix(".mp3.part")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", src,
        "-vn", "-sn", "-dn",              # drop video, subtitles, data
        "-map", "0:a:0",                  # first audio track only
        "-ac", str(a["channels"]),
        "-ar", str(a["sample_rate"]),
        "-c:a", "libmp3lame",
        "-b:a", str(a["bitrate"]),
    ]
    if a.get("filter"):
        cmd += ["-af", a["filter"]]
    # -f is required, not optional: the temp name ends in .part so ffmpeg cannot
    # infer a muxer from the extension and refuses to start.
    cmd += ["-f", "mp3", tmp]

    r = lib.run_cmd(cmd)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '').strip()[:500]}")

    # Only publish under the real name once ffmpeg has succeeded, so a killed
    # run never leaves a half-written mp3 that looks complete.
    tmp.replace(dest)


def run(cfg: dict, state: lib.State, only=None, limit=None, force=False, dry=False) -> int:
    files = discover(cfg)
    if only:
        files = [f for f in files if only(lib.stem_of(f))]
    if not files:
        log.info("audio: inbox empty, nothing to do")
        return 0

    # Checked here rather than on entry: an empty inbox is the common case on a
    # scheduled run, and that should not fail just because ffmpeg is absent.
    lib.require("ffmpeg", "Install it with: sudo apt install ffmpeg")

    processed = 0
    for src in files:
        if limit and processed >= limit:
            break
        stem = lib.stem_of(src)
        dest = cfg["p"]["outbox"] / f"{stem}.mp3"

        if state.has(stem, "audio") and dest.exists() and not force:
            log.debug("audio: %s already converted", stem)
            continue

        item = state.get(stem)
        item["source_name"] = src.name
        item["size"] = src.stat().st_size
        # Claim it now: these are set before conversion starts, and an unclaimed
        # entry is discarded when a concurrent save adopts the file's version.
        state.mark(stem)

        src_dur = lib.media_duration(src)
        log.info("audio: %s (%s, %.1f GB)", stem, lib.human(src_dur),
                 src.stat().st_size / 1024**3)

        # OBS leaves a file behind when a recording is started and immediately
        # stopped or crashes: a single frame, 0.033 s, ~100 KB. There is no
        # meeting in it, and converting it only produces an mp3 nothing can
        # decode. Reject it here, where the message can say what it actually is.
        floor = float(cfg["audio"].get("min_duration_s") or 0)
        if floor and src_dur is not None and src_dur < floor:
            msg = (f"source is only {src_dur:.2f}s - an aborted recording, not a "
                   f"meeting (audio.min_duration_s is {floor:g})")
            log.warning("audio: %s %s", stem, msg)
            if not dry:
                state.fail(stem, "audio", msg)
            continue

        if dry:
            processed += 1
            continue

        t0 = time.time()
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            convert(cfg, src, dest)
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
            log.error("audio: %s FAILED: %s", stem, exc)
            state.fail(stem, "audio", exc)
            continue

        out_dur = lib.media_duration(dest)
        # A truncated conversion is the failure mode that silently ruins a
        # transcript, so verify duration rather than trusting the exit code.
        #
        # An UNREADABLE output counts as a failure, not as "nothing to compare".
        # Requiring both durations to be truthy let the worst case through: an
        # aborted OBS recording (a single frame, 0.033 s) converts to a 333-byte
        # mp3 with no decodable frames, ffprobe returns None for it, the check
        # was skipped, and the meeting was marked converted. It then failed in
        # transcribe on every pass forever, because nothing upstream had noticed.
        msg = None
        if out_dur is None:
            msg = (f"conversion produced an unreadable file "
                   f"({dest.stat().st_size} bytes) - source is {src_dur or 0:.2f}s")
        elif src_dur and abs(src_dur - out_dur) > 2.0:
            msg = f"duration mismatch: source {src_dur:.1f}s vs audio {out_dur:.1f}s"
        if msg:
            log.error("audio: %s %s", stem, msg)
            state.fail(stem, "audio", msg)
            dest.unlink(missing_ok=True)
            continue

        start = lib.meeting_start(stem, src)
        state.done(
            stem, "audio", time.time() - t0,
            duration_s=out_dur,
            meeting_start=start.isoformat() if start else None,
        )
        log.info("audio: %s -> %s (%.0f MB, %.0fx realtime)", stem, dest.name,
                 dest.stat().st_size / 1024**2,
                 (out_dur or 0) / max(time.time() - t0, 0.001))

        if cfg["retention"].get("archive_source", True):
            archive = cfg["p"]["archive"]
            archive.mkdir(parents=True, exist_ok=True)
            try:
                src.replace(archive / src.name)
            except OSError:
                # Cross-device or locked file: copy then remove.
                import shutil as _sh
                _sh.copy2(src, archive / src.name)
                src.unlink(missing_ok=True)
            log.debug("audio: archived %s", src.name)

        processed += 1
    return processed
