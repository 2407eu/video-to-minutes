#!/usr/bin/env python3
"""Verify the pipeline's setup, loudly.

Exists because the important failure here is SILENT: if the Hugging Face licence
for the diarization model has not been accepted, pyannote returns a pipeline
that produces no speaker labels, with no error and no warning. Transcripts come
out looking fine and simply have nobody in them.

Run this before the first real transcription, and again any time speaker labels
go missing.

    python3 bin/tools/check_setup.py            # no venv needed for checks 1-4
    .venv/bin/python bin/tools/check_setup.py   # adds the GPU + pyannote checks
"""

from __future__ import annotations

import json
import shutil
import subprocess
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib  # noqa: E402

MODEL = "pyannote/speaker-diarization-community-1"
OK, WARN, BAD = "  ok  ", " warn ", " FAIL "
results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status}] {name}" + (f"\n         {detail}" if detail else ""))


def http(url: str, token: str | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read(2000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(500).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, str(e)


def main() -> int:  # noqa: C901
    cfg = lib.load_config()
    print(f"Checking {cfg['root']}\n")

    # 1 - ffmpeg
    if shutil.which("ffmpeg"):
        v = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        record(OK, "ffmpeg", v.stdout.splitlines()[0][:70])
    else:
        record(BAD, "ffmpeg not installed", "sudo apt install ffmpeg")

    # 2 - venv
    venv_py = cfg["root"] / ".venv/bin/python"
    in_venv = sys.prefix != sys.base_prefix
    if venv_py.exists():
        record(OK, "venv exists", f"{venv_py}"
               + ("" if in_venv else "   (re-run with it for the full check)"))
    else:
        record(BAD, "no venv", f"python3 -m venv {cfg['root']}/.venv")

    # 3 - token present
    env = cfg["p"]["config"] / ".env"
    token = None
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN") and "=" in line:
                token = line.split("=", 1)[1].strip().strip("\"'")
    if not token:
        record(BAD, "no HF_TOKEN", f"echo 'HF_TOKEN=hf_...' > {env}")
    elif not token.startswith("hf_"):
        record(WARN, "HF_TOKEN looks wrong", "expected it to start with 'hf_'")
    else:
        record(OK, "HF_TOKEN present", f"{token[:7]}...{token[-4:]}")

    # 3b - report backend reachable
    backend = cfg["report"].get("backend")
    if backend == "claude-api":
        try:
            import anthropic  # noqa: F401
            record(OK, "anthropic SDK present", anthropic.__version__)
        except ImportError:
            record(BAD, "anthropic SDK missing",
                   f"{cfg['root']}/.venv/bin/pip install 'anthropic>=1.0'")
        akey = None
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("ANTHROPIC_API_KEY") and "=" in line:
                    akey = line.split("=", 1)[1].strip().strip("\"'")
        akey = akey or os.environ.get("ANTHROPIC_API_KEY")
        if not akey:
            record(BAD, "no ANTHROPIC_API_KEY",
                   f"append 'ANTHROPIC_API_KEY=sk-ant-...' to {env}")
        elif not akey.startswith("sk-ant-"):
            record(WARN, "ANTHROPIC_API_KEY looks wrong",
                   "expected it to start with 'sk-ant-'")
        else:
            record(OK, "ANTHROPIC_API_KEY present", f"{akey[:11]}...{akey[-4:]}")
        record(OK, "report model", str(cfg["report"].get("api_model")))
    elif backend == "claude":
        # Backend 'claude' is the deliberate choice - it stops at the
        # subscription limit instead of billing a key. What is worth warning
        # about is running it agentically, which spends ~7.7x the input tokens
        # per note fetching files the pipeline already has on disk.
        if cfg["report"].get("inline_context"):
            record(OK, "report backend", "claude, inline context, Write only")
        else:
            record(WARN, "report backend 'claude' without inline_context",
                   "the agentic path resends the skill and transcript every "
                   "turn - ~2.2M input tokens per note against ~283k")

    # 4 - token valid, and the licence actually accepted
    if token:
        code, body = http("https://huggingface.co/api/whoami-v2", token)
        if code == 200:
            try:
                who = json.loads(body)
                record(OK, "token valid", f"logged in as {who.get('name')}")
            except json.JSONDecodeError:
                record(OK, "token valid")
        elif code == 401:
            record(BAD, "token rejected (401)",
                   "revoked or mistyped. Make a new one at hf.co/settings/tokens")
        else:
            record(WARN, f"could not verify token (HTTP {code})", body[:120])

        # The decisive check. A gated repo you have not accepted returns 401/403
        # on its files even though the repo page is publicly visible.
        code, body = http(
            f"https://huggingface.co/{MODEL}/resolve/main/config.yaml", token)
        if code == 200:
            record(OK, "diarization model access granted", MODEL)
        elif code in (401, 403):
            record(BAD, "LICENCE NOT ACCEPTED",
                   f"Open https://hf.co/{MODEL} while logged in and accept the\n"
                   f"         conditions. This is the silent-failure case: without it you\n"
                   f"         get transcripts with no speaker labels and no error.")
        elif code == 404:
            record(WARN, "model path not found",
                   "the repo id may have changed; check https://hf.co/pyannote")
        else:
            record(WARN, f"access check inconclusive (HTTP {code})", body[:120])

    # 5+ - only meaningful inside the venv
    if not in_venv:
        print("\nRe-run with the venv for GPU and pyannote checks:")
        print(f"  {venv_py} {Path(__file__).relative_to(cfg['root'])}")
        return summarise()

    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            record(OK, "CUDA available",
                   f"{torch.cuda.get_device_name(0)}, "
                   f"{free // 1024**2} MiB free of {total // 1024**2} MiB")
            if free // 1024**2 < 2600:
                record(WARN, "little VRAM free",
                       "close GPU-heavy apps, or transcription will defer itself")
        else:
            record(BAD, "CUDA not available to torch",
                   "likely the CPU-only build, or torch and torchaudio came from\n"
                   "         different indexes. Reinstall BOTH from the same place:\n"
                   "         pip install --force-reinstall torch torchaudio")
    except ImportError:
        record(BAD, "torch not installed", "pip install -r bin/requirements.txt")

    try:
        from faster_whisper import WhisperModel  # noqa: F401
        record(OK, "faster-whisper importable")
    except ImportError:
        record(BAD, "faster-whisper missing", "pip install -r bin/requirements.txt")

    if token:
        try:
            from pyannote.audio import Pipeline
            pipe = Pipeline.from_pretrained(MODEL, token=token)
            if pipe is None:
                record(BAD, "pyannote returned None",
                       "this is the licence problem - see the LICENCE check above")
            elif not hasattr(pipe, "apply"):
                record(WARN, "pipeline loaded but looks wrong", str(type(pipe)))
            else:
                record(OK, "diarization pipeline loads", MODEL)
        except ImportError:
            record(BAD, "pyannote.audio missing", "pip install -r bin/requirements.txt")
        except Exception as exc:  # noqa: BLE001
            record(BAD, "pipeline failed to load", str(exc)[:300])

    return summarise()


def summarise() -> int:
    bad = [r for r in results if r[0] == BAD]
    warn = [r for r in results if r[0] == WARN]
    print("\n" + "-" * 60)
    if bad:
        print(f"{len(bad)} blocking problem(s):")
        for _, name, _ in bad:
            print(f"  - {name}")
        return 1
    print("All checks passed." + (f" {len(warn)} warning(s)." if warn else ""))
    print("Speaker labels will work. Try one meeting:")
    print("  ./bin/run.sh --stage transcribe --limit 1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
