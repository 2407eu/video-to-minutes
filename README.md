# Meeting pipeline

Turns video-call recordings into Obsidian notes and Day One diary entries.
Nothing is processed unless you put it in `1_inbox` — this is a program you
point at files, not a job that goes looking for work.

```
1_inbox      you drop .mkv/.mp4 here
   |  ffmpeg, mono 16 kHz
2_outbox     .mp3
   |  faster-whisper large-v3 + pyannote diarization
3_transcripts  .txt / .timestamped.txt / .json / .speakers.yaml
   |  claude, using the meeting-minutes skill
4_minutes    Obsidian vault: Meetings/ People/ Topics/
5_log        Day One entries + dayone_import.zip
```

Built for WSL2 on a Windows machine with an NVIDIA GPU. The checkout can live
anywhere; the examples below are run from its root. On a Windows drive
(`/mnt/d/...`) the recordings, models and intermediates stay off the WSL
virtual disk.

## Setup (once)

```bash
sudo apt install ffmpeg                       # the only step needing a password
python3 -m venv .venv
.venv/bin/pip install -r bin/requirements.txt
```

Let pip resolve torch itself — do not pass `--index-url cu121`. That pins torch
to 2.5.1 while torchaudio still resolves to 2.11 from PyPI, and the pair fails at
import with `libcudart.so.13: cannot open shared object file`. The driver here
reports CUDA 13.1, so the default wheels are the right ones.

Then Hugging Face, for speaker labels:

1. Create a free account and accept the licence at
   <https://hf.co/pyannote/speaker-diarization-community-1>
2. Make a token at <https://hf.co/settings/tokens>
3. `echo 'HF_TOKEN=hf_...' > _config/.env`

## Fresh checkout

The git repository holds only the code, the docs and templates. Everything
personal is gitignored: recordings, transcripts, notes, `_state/`, the token
and the four `_config/*.yaml` files. After cloning:

```bash
cd _config
for f in people glossary taxonomy people.learned; do cp -n $f.example.yaml $f.yaml; done
cp -n .env.example .env                       # then put your real HF_TOKEN in it
mkdir -p ~/.claude/skills && cp -r ../skills/meeting-minutes ~/.claude/skills/   # the report stage reads it from there
cd ..
```

`skills/meeting-minutes/SKILL.md` in the repo is the tracked copy of the skill;
the pipeline reads the one under `~/.claude/skills/`, so keep the two in sync
when you edit the format.

Accepting the licence for the older `speaker-diarization-3.1` is **not**
sufficient — you get empty speaker labels with no error and no warning.

Then verify everything, including that the licence actually took:

```bash
.venv/bin/python bin/tools/check_setup.py
```

Run this before the first real transcription. The licence failure is silent —
without it you get complete transcripts with nobody in them, no error and no
warning — so the checker fetches a gated file and loads the real pipeline rather
than just confirming a token exists.

## Daily use

```powershell
# Windows: queue recordings from wherever the originals are kept, e.g. a NAS
# share (they are only copied, never moved)
.\bin\tools\add-from-nas.ps1              # interactive picker
.\bin\tools\add-from-nas.ps1 -Newest 3
```

The script needs to know where the originals are: pass `-Source`, set the
`MEETINGS_SOURCE` environment variable, or put the folder on the first line of
`_config\nas_source.txt` (gitignored). Copying files into `1_inbox` by hand
works just as well.

```bash
# WSL: process whatever is queued
./bin/run.sh

./bin/run.sh --status                 # what is where
./bin/run.sh --stage audio --limit 1  # one stage, one file
./bin/run.sh --only '2026-08-*'       # a subset
./bin/run.sh --force --only '2026-08-19*'   # redo
./bin/run.sh --lang de                # skip language detection
```

### Working off a big backlog

Transcription is limited by the GPU and takes days; writing minutes is limited by
your Claude account limit and takes minutes. They no longer wait for each other.
`drain.sh` runs both at once and keeps them running:

```bash
./bin/drain.sh start            # both queues, detached
./bin/drain.sh status           # what is running, and what is left
./bin/drain.sh watch            # follow both logs; Ctrl-C stops watching, not the work
./bin/drain.sh stop             # stop after the meeting in progress
./bin/drain.sh start report     # or just one of them
```

You do **not** need to keep a shell open — both loops are detached and survive
closing the terminal, logging to `_state/logs/drain-transcribe.log` and
`drain-report.log`. If you would rather watch them directly, two terminals does
the same thing:

```bash
./bin/run.sh --stage transcribe    # terminal 1
./bin/run.sh --stage report        # terminal 2
```

Each loop restarts its stage after every pass, which is the main reason to
prefer it over two terminals: a transcribe run killed mid-meeting — OOM, WSL
shutting down, the machine sleeping — otherwise leaves the queue stopped until
you notice. Nothing is lost when that happens; work is recorded per meeting, so
an interrupted one simply has no state entry yet and is picked up again.

Notes are written four at a time (`report.jobs` in `config.yaml`), which is what
makes a long backlog tractable: about 3 minutes each, four at once, so roughly
four hours for 375 meetings rather than twenty. Raise it if you want to go
faster — the limit is your account, not this machine, and hitting it just pauses
the drain. Set it to 1 for one-at-a-time behaviour.

A report pass runs until the queue is empty or your account limit stops it, then
waits 5 minutes and tries again — so a limit just pauses the drain rather than
ending it. Transcribe retries after 1 minute.

Each stage takes its own lock, so neither blocks the other and neither can be
started twice by accident. The hourly scheduled task is unaffected: if it fires
while these are running it quietly does the other stages and skips those.

Day One import (no CLI or API exists on Windows, so this is the automated route):

```bash
# ALWAYS validate the schema with one entry before a batch
.venv/bin/python bin/tools/build_dayone_zip.py --limit 1 --out /tmp/test.zip
.venv/bin/python bin/tools/build_dayone_zip.py --since 2026-08-01
# then: Day One -> Settings -> Import -> JSON zip
```

## Scheduling

Windows Task Scheduler, not cron — cron only runs while WSL happens to be up,
whereas `wsl.exe` starts the distro on demand.

```
Program:   C:\Windows\System32\wsl.exe
Arguments: -d Ubuntu -u <wsl-user> -- /path/to/Meetings/bin/run.sh
Trigger:   hourly
```

`run.sh` exits in milliseconds when there is nothing queued. Transcription
defers itself while the GPU is busy (see `gpu:` in `config.yaml`) so it never
fights you for the card.

## Fixing bad output

**Wrong or missing speaker names.** Open
`3_transcripts/<stem>.speakers.yaml`, fill in `names:`, then:

```bash
./bin/run.sh --rename --only '<stem>*'
./bin/run.sh --stage report --force --only '<stem>*'
```

**Garbled words.** Add them to `_config/glossary.yaml`:

- `prompt_terms` biases the decoder *before* transcription — best for names and
  jargon it should know.
- `corrections` is a literal find/replace applied *after*. Only add unambiguous
  multi-word phrases; `"Kilo" -> "Kino"` would corrupt real sentences.
- `review_candidates` is for suspicious strings you have not confirmed. Nothing
  there is applied — it is a to-do list.

Each fix compounds across every future meeting, so it is worth doing as you go.

**Tag drift.** `_config/taxonomy.yaml` is the controlled vocabulary. New tags
the model invents land under `tags.unsorted`; move them into a real category or
add an entry to `aliases` to redirect them. Left alone for a hundred notes, tag
drift is what turns a graph into a pile.

## Retention

`retention.retain_days` in `config.yaml` (default 30) deletes each meeting's
mp3, transcripts, archived copy and state entry that many days after its note is
written. The note and diary log are never touched. Force it for one meeting:

```bash
./bin/run.sh --forget '2026-01-15*'
./bin/run.sh --forget-all-processed
```

Trade-off: a forgotten meeting cannot be re-processed with a better model or a
fixed glossary without re-converting the original. Set `retain_days: null` to
keep intermediates indefinitely.

## Layout

| Path | |
|---|---|
| `_config/config.yaml` | paths, codec, model, GPU thresholds, retention |
| `_config/glossary.yaml` | domain vocabulary and known mis-hearings |
| `_config/people.yaml` | hand-authored roster — never rewritten by the pipeline |
| `_config/people.learned.yaml` | machine-discovered names, promote them upward |
| `_config/taxonomy.yaml` | controlled tag vocabulary and topic notes |
| `_config/.env` | `HF_TOKEN=...` |
| `_config/nas_source.txt` | optional: where `add-from-nas.ps1` finds the originals |
| `_state/state.json` | per-meeting stage tracking; safe to delete to start over |
| `_state/logs/` | one log per run, last 60 kept |
| `_archive/` | inbox copies after conversion (the originals stay where they were) |
| `~/.claude/skills/meeting-minutes/SKILL.md` | what the notes and logs look like |

The output format lives in the skill, not in the code. If the notes are the
wrong shape — too terse, wrong sections, log not sounding like you — edit
`SKILL.md` and re-run the report stage with `--force`.

## Notes on the transcript engines

Local Whisper is the default. TurboScribe still works as a manual fallback:
drop its `.txt` export into `3_transcripts/_turboscribe_in/` and the rest of the
pipeline treats it identically. Both write the same output shape on purpose, so
you can compare them on the same meeting.

Two things to know when comparing:

- TurboScribe's **plain-text** export has no timestamps and often no speakers.
  The pipeline flags those timings as synthetic and skips writing a timestamped
  file rather than inventing times. Prefer its timestamped export.
- Its German output is noticeably weaker than its English. Typical failures
  (*Cloud Code* for Claude Code, *App-Sönnummer* for AS-Nummer) belong in the
  glossary and make a decent head-to-head test.

## Licence

MIT — see [LICENSE](LICENSE).
