"""Stage 2 - MP3 -> transcript, with speaker labels.

Pipeline: language detection (multi-window) -> faster-whisper -> free the model
-> pyannote diarization -> merge by temporal overlap -> glossary corrections.

Whisper and pyannote run SEQUENTIALLY with the model freed in between. This is
not a style choice: only ~4.3 GB of the 8 GB card is free because the Windows
desktop holds the rest, and running both at once OOMs.

Output is written in the same shape TurboScribe produces, so a transcript from
either source is interchangeable downstream.
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path

import lib
from lib import log


# ------------------------------------------------------------------ formatting


def ts(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def write_outputs(cfg: dict, stem: str, language: str, segments: list[dict],
                  duration: float | None, engine: str,
                  synthetic_timings: bool = False) -> None:
    """Write the three artefacts: .txt, .timestamped.txt, .json.

    When timings are synthetic (plain-text TurboScribe input) the timestamped
    variant is skipped rather than written with invented times.
    """
    tdir = cfg["p"]["transcripts"]
    tdir.mkdir(parents=True, exist_ok=True)
    audio_name = f"{stem}.mp3"

    # .txt - speaker blocks, consecutive same-speaker segments merged.
    lines = [f"Transcript: {audio_name}", ""]
    current = None
    buf: list[str] = []
    for seg in segments:
        spk = seg.get("speaker") or "Unknown"
        if spk != current:
            if buf:
                lines += [" ".join(buf).strip(), ""]
            lines.append(f"[{spk}]")
            buf = []
            current = spk
        buf.append(seg["text"].strip())
    if buf:
        lines += [" ".join(buf).strip(), ""]
    (tdir / f"{stem}.txt").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # .timestamped.txt - TurboScribe's layout, plus the speaker when known.
    tpath = tdir / f"{stem}.timestamped.txt"
    if synthetic_timings:
        tpath.unlink(missing_ok=True)
    else:
        tl = [f"Transcript: {audio_name}", f"Detected language: {language}", ""]
        for seg in segments:
            spk = seg.get("speaker")
            prefix = f"{spk}: " if spk and spk != "Unknown" else ""
            tl.append(f"[{ts(seg['start'])} - {ts(seg['end'])}] {prefix}{seg['text'].strip()}")
        tpath.write_text("\n".join(tl) + "\n", encoding="utf-8")

    # .json - the machine-readable form the report stage consumes.
    speakers = sorted({s.get("speaker") for s in segments if s.get("speaker")})
    payload = {
        "stem": stem,
        "engine": engine,
        "language": language,
        "duration_s": duration,
        "timings": "synthetic" if synthetic_timings else "actual",
        "speakers": speakers,
        "segments": segments,
    }
    (tdir / f"{stem}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
    )


# -------------------------------------------------------------------- glossary


def build_initial_prompt(glossary: dict) -> str | None:
    """Flatten prompt_terms into a decoder hint.

    Kept deliberately short: initial_prompt is a bias, not a dictionary, and an
    over-long one measurably degrades output.
    """
    terms: list[str] = []
    for group in (glossary.get("prompt_terms") or {}).values():
        terms.extend(group or [])
    if not terms:
        return None
    # Phrased as prose because that is what the decoder was trained on.
        # A bare comma list biases toward list-like output.
    return ("Ein Meeting über " + ", ".join(terms[:40]) + ".")[:900]


def apply_corrections(text: str, corrections: dict) -> str:
    for pattern, replacement in (corrections or {}).items():
        if pattern.startswith("(?") or "\\" in pattern:
            try:
                text = re.sub(pattern, replacement, text)
                continue
            except re.error:
                log.warning("glossary: bad regex %r, treating as literal", pattern)
        text = text.replace(pattern, replacement)
    return text


# ------------------------------------------------------------ language / model


def detect_language(model, audio, cfg: dict) -> str:
    """Majority vote across several windows.

    The default single 30 s probe is unreliable here: calls routinely open with
    small talk in the other language before the actual meeting starts.
    """
    tc = cfg["transcribe"]
    if tc.get("language"):
        return tc["language"]

    sr = 16000
    win = int(tc.get("language_probe_seconds", 30)) * sr
    n = int(tc.get("language_probe_windows", 5))
    total = len(audio)
    if total <= win or n <= 1:
        try:
            lang, _prob, _all = model.detect_language(audio=audio[:win])
            return lang
        except Exception:  # noqa: BLE001
            return "de"

    votes: dict[str, float] = {}
    # Skip the first and last 5% - greetings and goodbyes are the least
    # representative part of the call.
    lo, hi = int(total * 0.05), int(total * 0.95)
    step = max((hi - lo - win) // (n - 1), 1)
    for i in range(n):
        start = lo + i * step
        chunk = audio[start:start + win]
        if len(chunk) < sr * 5:
            continue
        try:
            lang, prob, _ = model.detect_language(audio=chunk)
        except Exception:  # noqa: BLE001
            continue
        votes[lang] = votes.get(lang, 0.0) + float(prob)
    if not votes:
        return "de"
    best = max(votes, key=votes.get)
    log.info("language: %s (votes %s)", best,
             {k: round(v, 2) for k, v in sorted(votes.items(), key=lambda kv: -kv[1])})
    return best


def free_gpu() -> None:
    """Release VRAM. Callers must `del` their own reference first.

    Taking the object as an argument does not work: `del` inside this function
    only drops the local name, while the caller's variable keeps the model alive
    until its frame exits. That silently defeated the whole point of sequencing
    Whisper before pyannote.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ diarization


def diarize(cfg: dict, mp3: Path, hf_token: str | None,
            audio=None) -> list[tuple[float, float, str]]:
    """Return [(start, end, label)] using pyannote's exclusive output.

    Exclusive mode guarantees one speaker at a time, which is what makes
    merging with Whisper's coarser segment timestamps tractable.

    Pass `audio` (the already-decoded 16 kHz waveform) whenever you have it.
    Handing pyannote the mp3 path instead makes it seek in the file, and mp3
    frame boundaries are not sample-exact, so a 10 s chunk comes back a few
    samples short and pyannote raises. Feeding the waveform also avoids
    decoding the file a second time.

    Never raises: a failure here costs speaker labels, and losing a good
    transcript over that would be a bad trade.
    """
    dc = cfg["diarize"]
    if not dc.get("enabled", True):
        return []
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        log.warning("diarization unavailable (%s); continuing without speakers", exc)
        return []

    try:
        pipeline = Pipeline.from_pretrained(dc["model"], token=hf_token)
    except Exception as exc:  # noqa: BLE001
        log.error(
            "diarization model failed to load: %s\n"
            "  Accept the licence at https://hf.co/%s and put the token in "
            "_config/.env as HF_TOKEN. Note: accepting the older "
            "speaker-diarization-3.1 licence is NOT sufficient - you get empty "
            "labels with no error.", exc, dc["model"],
        )
        return []
    if pipeline is None:
        log.error("diarization returned no pipeline - licence probably not accepted")
        return []

    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    kwargs = {}
    if dc.get("min_speakers"):
        kwargs["min_speakers"] = int(dc["min_speakers"])
    if dc.get("max_speakers"):
        kwargs["max_speakers"] = int(dc["max_speakers"])

    if audio is not None:
        import numpy as np
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype="float32"))
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)          # pyannote wants (channel, time)
        source = {"waveform": wav, "sample_rate": 16000}
    else:
        source = str(mp3)

    try:
        output = pipeline(source, **kwargs)
    except Exception as exc:  # noqa: BLE001
        log.error("diarization failed (%s: %s); keeping the transcript without "
                  "speaker labels", type(exc).__name__, str(exc)[:300])
        del pipeline
        free_gpu()
        return []

    ann = None
    if dc.get("exclusive", True):
        ann = getattr(output, "exclusive_speaker_diarization", None)
    if ann is None:
        ann = getattr(output, "speaker_diarization", output)

    turns = [(float(t.start), float(t.end), str(spk)) for t, _, spk in ann.itertracks(yield_label=True)]
    del pipeline
    free_gpu()
    log.info("diarization: %d turns, %d speakers", len(turns), len({t[2] for t in turns}))
    return turns


def assign_speakers(segments: list[dict], turns: list[tuple[float, float, str]]) -> None:
    """Give each segment the speaker it overlaps most in time."""
    if not turns:
        return
    for seg in segments:
        best, best_overlap = None, 0.0
        for tstart, tend, label in turns:
            if tend <= seg["start"]:
                continue
            if tstart >= seg["end"]:
                break
            overlap = min(seg["end"], tend) - max(seg["start"], tstart)
            if overlap > best_overlap:
                best, best_overlap = label, overlap
        seg["speaker"] = best or "Unknown"


def detect_self_introductions(segments: list[dict], people: dict) -> dict[str, str]:
    """Map labels to real names, but only from explicit self-introductions.

    Deliberately conservative. Guessing who is speaking from indirect cues is
    unreliable, so anything less certain than "my name is X" is left for the
    report stage, which has the whole conversation to reason over.
    """
    known = {}
    for p in (people.get("people") or []):
        for name in [p["name"], *(p.get("aliases") or [])]:
            known[name.lower()] = p["name"]
    if not known:
        return {}

    patterns = [
        r"\b(?:my name is|this is|i'?m)\s+(\w+)",
        r"\b(?:hier ist|mein name ist|ich bin)\s+(\w+)",
        r"\b(\w+)\s+(?:speaking|hier)\b",
    ]
    mapping: dict[str, str] = {}
    for seg in segments:
        label = seg.get("speaker")
        if not label or label in mapping or not label.startswith("SPEAKER_"):
            continue
        for pat in patterns:
            m = re.search(pat, seg["text"], re.IGNORECASE)
            if m and m.group(1).lower() in known:
                mapping[label] = known[m.group(1).lower()]
                log.info("speaker: %s -> %s (self-introduction)", label, mapping[label])
                break
    return mapping


def write_speaker_sidecar(cfg: dict, stem: str, segments: list[dict],
                          mapping: dict[str, str], synthetic_timings: bool = False) -> None:
    """Sidecar the report stage fills in and you can correct by hand.

    Includes each label's longest utterances as identification material.
    """
    import yaml

    labels = sorted({s.get("speaker") for s in segments if s.get("speaker")})
    # A label that is already a name (TurboScribe exports, or a previous rename)
    # needs no resolving - pre-fill it so it is obvious nothing is outstanding.
    names = {
        label: mapping.get(label) or (None if label.startswith("SPEAKER_") else label)
        for label in labels
    }
    unresolved = [k for k, v in names.items() if not v]

    samples = {}
    for label in labels:
        if names[label] and label not in mapping:
            continue          # already identified; samples are just noise
        texts = sorted(
            (s["text"].strip() for s in segments if s.get("speaker") == label),
            key=len, reverse=True,
        )
        samples[label] = [t[:400] for t in texts[:3]]

    payload = {
        "stem": stem,
        "note": ("All speakers identified." if not unresolved else
                 "Fill in `names` for the labels below, then re-run with --rename."),
        "names": names,
    }
    if not synthetic_timings:
        payload["talk_time_s"] = {
            label: round(sum(s["end"] - s["start"] for s in segments
                             if s.get("speaker") == label), 1)
            for label in labels
        }
    else:
        # The plain-text TurboScribe export carries no timings, so the parser
        # synthesises them. Reporting talk time from those would be a fiction.
        payload["talk_time_s"] = "unavailable (source had no timestamps)"
    if samples:
        payload["samples"] = samples

    path = cfg["p"]["transcripts"] / f"{stem}.speakers.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")


# ----------------------------------------------------------- turboscribe input


TS_LINE = re.compile(r"^\[(\d+):(\d{2}):(\d{2})\s*-\s*(\d+):(\d{2}):(\d{2})\]\s*(.*)$")
SPK_LINE = re.compile(r"^\[([^\]]{1,40})\]\s*$")


def parse_turboscribe(text: str) -> tuple[str | None, list[dict], bool]:
    """Parse either TurboScribe export shape into segments.

    Returns (language, segments, synthetic_timings). The plain-text export has
    no timestamps at all, so in that case timings are fabricated placeholders
    and callers must not present them as real.
    """
    language = None
    segments: list[dict] = []
    speaker = None
    pending: list[str] = []
    clock = 0.0
    saw_timestamps = False

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Transcript:"):
            continue
        if line.lower().startswith("detected language:"):
            language = line.split(":", 1)[1].strip()
            continue

        m = TS_LINE.match(line)
        if m:
            saw_timestamps = True
            h1, m1, s1, h2, m2, s2, body = m.groups()
            start = int(h1) * 3600 + int(m1) * 60 + int(s1)
            end = int(h2) * 3600 + int(m2) * 60 + int(s2)
            spk = speaker
            if ":" in body[:30]:
                head, rest = body.split(":", 1)
                if len(head.split()) <= 3 and head.strip():
                    spk, body = head.strip(), rest.strip()
            segments.append({"start": float(start), "end": float(end),
                             "text": body.strip(), "speaker": spk})
            continue

        m = SPK_LINE.match(line)
        if m:
            if pending:
                segments.append({"start": clock, "end": clock + 1.0,
                                 "text": " ".join(pending), "speaker": speaker})
                clock += 1.0
                pending = []
            speaker = m.group(1).strip()
            continue

        if line:
            pending.append(line)

    if pending:
        segments.append({"start": clock, "end": clock + 1.0,
                         "text": " ".join(pending), "speaker": speaker})
    return language, segments, not saw_timestamps


def adopt_turboscribe(cfg: dict, state: lib.State, force: bool = False) -> int:
    """Take .txt files dropped in _turboscribe_in and treat them as transcripts."""
    indir = cfg["p"]["turboscribe_in"]
    if not indir.exists():
        return 0
    glossary = lib.load_yaml("glossary.yaml")
    adopted = 0

    for path in sorted(indir.glob("*.txt")):
        stem = lib.stem_of(path)
        if state.has(stem, "transcribe") and not force:
            log.debug("turboscribe: %s already transcribed, skipping", stem)
            continue
        language, segments, synthetic = parse_turboscribe(
            path.read_text(encoding="utf-8", errors="replace"))
        if not segments:
            log.warning("turboscribe: %s parsed to nothing, skipping", path.name)
            continue
        for seg in segments:
            seg["text"] = apply_corrections(seg["text"], glossary.get("corrections"))

        item = state.get(stem)
        start = lib.meeting_start(stem, path)
        write_outputs(cfg, stem, language or "unknown", segments,
                      item.get("duration_s"), engine="turboscribe",
                      synthetic_timings=synthetic)
        write_speaker_sidecar(cfg, stem, segments, {}, synthetic_timings=synthetic)
        if synthetic:
            log.info("turboscribe: %s had no timestamps - timings are placeholders", stem)
        state.done(stem, "transcribe", None,
                   language=language or "unknown", engine="turboscribe",
                   speakers=sorted({s.get("speaker") for s in segments if s.get("speaker")}),
                   meeting_start=item.get("meeting_start")
                   or (start.isoformat() if start else None))
        path.replace(cfg["p"]["transcripts"] / f"{stem}.turboscribe.txt")
        log.info("turboscribe: adopted %s (%d segments)", stem, len(segments))
        adopted += 1
    return adopted


# ------------------------------------------------------------------------- run


def load_hf_token(cfg: dict) -> str | None:
    import os
    env = cfg["p"]["config"] / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN") and "=" in line:
                return line.split("=", 1)[1].strip().strip("\"'")
    return os.environ.get("HF_TOKEN")


def transcribe_one(cfg: dict, mp3: Path, glossary: dict, people: dict,
                   hf_token: str | None, lang_override: str | None) -> dict:
    from faster_whisper import WhisperModel, decode_audio

    tc = cfg["transcribe"]
    audio = decode_audio(str(mp3), sampling_rate=16000)

    model = WhisperModel(tc["model"], device=tc.get("device", "cuda"),
                         compute_type=tc.get("compute_type", "int8_float16"))

    language = lang_override or detect_language(model, audio, cfg)
    prompt = build_initial_prompt(glossary)

    seg_iter, info = model.transcribe(
        audio,
        language=language,
        beam_size=int(tc.get("beam_size", 5)),
        vad_filter=bool(tc.get("vad_filter", True)),
        condition_on_previous_text=bool(tc.get("condition_on_previous_text", False)),
        initial_prompt=prompt,
    )
    segments = [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip(), "speaker": None}
        for s in seg_iter if s.text and s.text.strip()
    ]
    duration = float(getattr(info, "duration", 0)) or lib.media_duration(mp3)
    # Must happen before pyannote loads: both models will not fit at once.
    del model
    free_gpu()
    log.info("whisper: %d segments, language=%s", len(segments), language)

    turns = diarize(cfg, mp3, hf_token, audio=audio)
    assign_speakers(segments, turns)

    mapping = detect_self_introductions(segments, people)
    for seg in segments:
        if seg.get("speaker") in mapping:
            seg["speaker"] = mapping[seg["speaker"]]
        seg["text"] = apply_corrections(seg["text"], glossary.get("corrections"))

    return {"language": language, "segments": segments, "duration": duration,
            "mapping": mapping}


def run(cfg: dict, state: lib.State, only=None, limit=None, force=False,
        dry=False, lang=None) -> int:
    adopted = adopt_turboscribe(cfg, state, force=force)

    pending = []
    exhausted = []
    for mp3 in sorted(cfg["p"]["outbox"].glob("*.mp3")):
        stem = lib.stem_of(mp3)
        if only and not only(stem):
            continue
        if state.has(stem, "transcribe") and not force:
            continue
        if lib.exhausted(cfg, state, stem, force):
            exhausted.append(stem)
            continue
        pending.append(mp3)

    if exhausted:
        log.info("transcribe: skipping %d meeting(s) that keep failing "
                 "(max_retries); --force to try again: %s",
                 len(exhausted), ", ".join(exhausted[:5])
                 + (" ..." if len(exhausted) > 5 else ""))

    if not pending:
        if not adopted:
            log.info("transcribe: nothing pending")
        return adopted

    reason = lib.gpu_busy(cfg)
    if reason:
        log.warning("transcribe: deferring %d file(s) - %s", len(pending), reason)
        return adopted

    glossary = lib.load_yaml("glossary.yaml")
    people = lib.load_people()
    hf_token = load_hf_token(cfg)
    if not hf_token and cfg["diarize"].get("enabled", True):
        log.warning("no HF_TOKEN in _config/.env - transcripts will have no speaker labels")

    done = adopted
    for mp3 in pending:
        if limit and (done - adopted) >= limit:
            break
        stem = lib.stem_of(mp3)
        log.info("transcribe: %s (%s)", stem, lib.human(lib.media_duration(mp3)))
        if dry:
            done += 1
            continue

        t0 = time.time()
        try:
            result = transcribe_one(cfg, mp3, glossary, people, hf_token, lang)
            # Inside the try on purpose: a failure here used to propagate out of
            # run() and take the whole queue down with it, so one unwritable
            # transcript cost every meeting still waiting behind it.
            write_outputs(cfg, stem, result["language"], result["segments"],
                          result["duration"],
                          engine=f"whisper-{cfg['transcribe']['model']}")
            write_speaker_sidecar(cfg, stem, result["segments"], result["mapping"])
        except Exception as exc:  # noqa: BLE001
            log.exception("transcribe: %s FAILED", stem)
            state.fail(stem, "transcribe", exc)
            continue

        elapsed = time.time() - t0
        state.done(stem, "transcribe", elapsed,
                   language=result["language"],
                   engine=f"whisper-{cfg['transcribe']['model']}",
                   duration_s=result["duration"],
                   speakers=sorted({s["speaker"] for s in result["segments"] if s.get("speaker")}))
        log.info("transcribe: %s done in %s (%.1fx realtime)", stem,
                 lib.human(elapsed), (result["duration"] or 0) / max(elapsed, 0.001))
        done += 1
    return done
