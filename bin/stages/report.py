"""Stage 3 - transcript -> Obsidian note + diary log.

Delegates the writing to a model, then does the deterministic bookkeeping here
(filename slug, wikilink stubs, taxonomy updates) rather than trusting the model
to get it right every time across hundreds of notes.

Three backends. `claude` (headless Claude Code) is the default and runs with
`inline_context: true`, which hands it the skill, the reference files and the
transcript in the prompt and allows it only `Write` - the agentic alternative
resends all of it on every turn. `claude-api` is one Messages API call, built and
tested but switched off: it bills a key instead of stopping at the subscription
limit. `ollama` is local and untested. The last two have no file tools, so they
return delimited text which this module writes. Backend-independent
post-processing keeps all three consistent.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import lib
from lib import log

NOTE_DELIM = "===== NOTE ====="
LOG_DELIM = "===== LOG ====="

WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")


def link_names(text: str) -> set[str]:
    """Wikilink targets in `text`, with names that wrapped across lines repaired.

    A frontmatter list long enough to wrap puts a newline *inside* a link -
    `[[Priya\nExample]]` - and the pattern happily matches it, so
    `create_stubs` used to write a file whose NAME contained a newline, and
    Obsidian showed a broken link. Five of those accumulated before anyone
    noticed.

    Collapsing the whitespace is the fix rather than excluding `\n` from the
    pattern: refusing to match would make such a link vanish from stub creation
    and people-learning altogether, which is a quieter version of the same bug.
    Here the name that was meant - `Priya Example` - is what comes out, and
    it lands on the stub that already exists.
    """
    return {re.sub(r"\s+", " ", m.group(1)).strip()
            for m in WIKILINK.finditer(text)}

# Markers in a failed `claude` invocation that mean "the account is out of
# quota", not "this meeting is broken". The distinction matters: the claude
# backend shares one account limit with any interactive session, so once the
# limit is reached every remaining meeting fails within seconds. Treating those
# as per-meeting failures inflates every `retries` counter and buries the one
# real cause under eighty identical errors.
RATE_LIMIT_MARKERS = (
    "session limit",
    "usage limit",
    "rate limit",
    "rate_limit",
    "too many requests",
    "429",
    "quota",
)


class StageBlocked(RuntimeError):
    """Nothing is wrong with this meeting - the stage cannot run at all.

    The distinction from an ordinary failure is what keeps the state honest: the
    next meeting would fail identically, so `run()` stops instead of marching
    through the queue, and no `retries` counter is touched.
    """


class RateLimited(StageBlocked):
    """Account limit reached."""


class NotConfigured(StageBlocked):
    """A credential or dependency the backend needs is absent."""


# ------------------------------------------------------------------- prompting


def transcript_for(cfg: dict, stem: str) -> tuple[Path, bool]:
    """The text transcript to hand the model, and whether it carries timings.

    Prefers `.timestamped.txt` over `.txt`. Both are one Read call - 842 lines
    against 214 on a 93-minute meeting, well inside the 2000-line limit - so the
    timings cost ~7k tokens and no extra round trip. That buys exact talk time
    per speaker (the evidence speaker attribution actually turns on) and the
    meeting's shape over time, which is how "the last five minutes" becomes
    locatable at all rather than just "the last stretch of text".

    Falls back to `.txt` because `write_outputs` deletes the timestamped variant
    when timings are synthetic (plain-text TurboScribe input) rather than
    writing invented times - so for those meetings it does not exist.
    """
    tdir = cfg["p"]["transcripts"]
    stamped = tdir / f"{stem}.timestamped.txt"
    if stamped.exists():
        return stamped, True
    return tdir / f"{stem}.txt", False


def build_prompt(cfg: dict, stem: str, tjson: Path, ttxt: Path, note_path: Path,
                 log_path: Path | None, meeting_start: dt.datetime | None) -> str:
    """Both backends get the same content, from different files.

    The claude backend is pointed at the `.txt`, not the `.json`: same words,
    same speaker labels, but ~200 lines instead of the pretty-printed `.json`'s
    ~5000. That is one Read call rather than three, and roughly a third of the
    tokens sitting in context for every subsequent turn of the agentic loop.
    Nothing downstream uses the per-segment timings the `.json` adds - the only
    duration in a note comes from `duration_s` in the state.

    Ollama has no file tools, so it still gets the `.json` parsed in here.
    """
    when = meeting_start.strftime("%Y-%m-%d %H:%M") if meeting_start else "unknown"
    date = meeting_start.strftime("%Y-%m-%d") if meeting_start else "unknown"
    time_s = meeting_start.strftime("%H:%M") if meeting_start else "unknown"

    if cfg["report"]["backend"] == "claude" and cfg["report"].get("inline_context"):
        # Everything inline, one tool call out. The agentic default spends its
        # turns on six Reads, two Greps and two Edits, and every turn resends
        # the whole context - 24 turns, 1,647,669 input tokens, for a ~30k job.
        # The pipeline already has all of that on disk, so it hands it over
        # instead of paying the model to go and fetch it.
        system, user = build_api_messages(cfg, stem, ttxt, meeting_start,
                                          log_path is not None)
        target = (f"Write the finished note to exactly this path using the Write "
                  f"tool:\n  {note_path}\n")
        if log_path is not None:
            target += f"Write the diary log to exactly this path:\n  {log_path}\n"
        return (
            f"Write meeting minutes. The format rules, the reference files and "
            f"the full transcript all follow; nothing needs to be looked up.\n\n"
            f"===== FORMAT RULES AND REFERENCE FILES =====\n\n{system}\n\n"
            f"===== THIS MEETING =====\n\n{user}\n\n"
            f"===== WHAT TO DO =====\n\n"
            f"Everything you need is above: the format rules, the reference "
            f"files and the full transcript. Do not read, search or edit any "
            f"file - you have no tools for it and nothing is missing. Do not "
            f"update the speakers sidecar.\n\n"
            f"{target}"
            f"Emit no delimiters and print nothing - the file content is the "
            f"whole output."
        )

    if cfg["report"]["backend"] == "claude":
        outputs = f"Write the meeting note to exactly this path:\n  {note_path}\n"
        if log_path is not None:
            outputs += f"Write the diary log to exactly this path:\n  {log_path}\n"
        else:
            outputs += ("Do not write a diary log. The meeting note is the only "
                        "output.\n")
        return (
            f"Use the meeting-minutes skill to process the meeting transcript at "
            f"{ttxt}.\n\n"
            f"Meeting date: {date}\nMeeting time: {time_s}\n\n"
            f"{outputs}\n"
            f"Reference files:\n"
            f"  people:   {cfg['p']['config'] / 'people.yaml'}\n"
            f"  people (machine-learned, less reliable): "
            f"{cfg['p']['config'] / 'people.learned.yaml'}\n"
            f"  taxonomy: {cfg['p']['config'] / 'taxonomy.yaml'}\n"
            f"  glossary: {cfg['p']['config'] / 'glossary.yaml'}\n"
            f"  speakers: {cfg['p']['transcripts'] / (stem + '.speakers.yaml')}\n\n"
            f"If speaker labels in the transcript are still SPEAKER_00-style, work out "
            f"who is who from the conversation and update the speakers sidecar's `names` "
            f"map before writing the note. Do not guess when the evidence is weak - "
            f"leave the name null.\n\n"
            + ("Write both files. Do not print them."
               if log_path is not None else
               "Write the note. Do not print it.")
        )

    # Ollama: no tools, so ask for delimited text and write it here.
    transcript = json.loads(tjson.read_text(encoding="utf-8"))
    body = "\n".join(
        f"[{s.get('speaker') or '?'}] {s['text']}" for s in transcript["segments"]
    )
    skill = (Path.home() / ".claude/skills/meeting-minutes/SKILL.md")
    instructions = skill.read_text(encoding="utf-8") if skill.exists() else ""
    if log_path is None:
        wanted = (f"Produce exactly one document, the meeting note, and nothing "
                  f"else. Do not write a diary log.\n\n")
    else:
        wanted = (f"Produce exactly two documents separated by the delimiters "
                  f"below, and nothing else:\n\n{NOTE_DELIM}\n<the meeting note>\n"
                  f"{LOG_DELIM}\n<the diary log>\n\n")
    return (
        f"{instructions}\n\n"
        f"---\n\nMeeting of {when}.\n\n"
        f"{wanted}"
        f"---\n\n{body}"
    )


def load_api_key(cfg: dict) -> str | None:
    """The pipeline's own API key, from _config/.env or the environment.

    Deliberately does NOT fall back to ANTHROPIC_AUTH_TOKEN, and passes the key
    to the client explicitly rather than letting the SDK resolve credentials.
    A bare Anthropic() would happily pick up whatever OAuth token happens to be
    in the environment - typically an interactive session's - which is both
    short-lived and the very subscription quota this backend exists to avoid.
    """
    import os

    env = cfg["p"]["config"] / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY") and "=" in line:
                key = line.split("=", 1)[1].strip().strip("\"'")
                if key:
                    return key
    return os.environ.get("ANTHROPIC_API_KEY") or None


def build_api_messages(cfg: dict, stem: str, ttxt: Path,
                       meeting_start: dt.datetime | None,
                       want_log: bool) -> tuple[str, str]:
    """Split the prompt into a cacheable system half and a per-meeting half.

    Everything stable across meetings - the skill and the four reference files,
    ~5k tokens - goes in `system` behind one cache breakpoint. Only the
    transcript varies. Over a queue of 85 meetings that prefix is written once
    and read back at a tenth of the price; the alternative, one flat prompt,
    pays for it 85 times.
    """
    skill = Path.home() / ".claude/skills/meeting-minutes/SKILL.md"
    if not skill.exists():
        raise NotConfigured(f"skill not found at {skill}")

    # Drop the skill's YAML frontmatter: it is loader metadata (name,
    # description), not instruction, and leaving it in means the text starts
    # with `---`, which the claude CLI parses as an option and rejects.
    body = skill.read_text(encoding="utf-8")
    if body.startswith("---"):
        end = body.find("\n---", 3)
        if end != -1:
            body = body[end + 4:]
    parts = [body.lstrip("\n")]
    for name in ("people.yaml", "people.learned.yaml", "taxonomy.yaml",
                 "glossary.yaml"):
        path = cfg["p"]["config"] / name
        if path.exists():
            label = ("people (machine-learned, less reliable)"
                     if name == "people.learned.yaml" else name)
            parts.append(f"# Reference file: {label}\n\n"
                         + path.read_text(encoding="utf-8"))
    system = "\n\n---\n\n".join(parts)

    when = meeting_start.strftime("%Y-%m-%d %H:%M") if meeting_start else "unknown"
    date = meeting_start.strftime("%Y-%m-%d") if meeting_start else "unknown"
    time_s = meeting_start.strftime("%H:%M") if meeting_start else "unknown"
    stamped = ttxt.name.endswith(".timestamped.txt")

    if want_log:
        wanted = (f"Produce exactly two documents, separated by the delimiters "
                  f"below and with nothing outside them:\n\n"
                  f"{NOTE_DELIM}\n<the meeting note>\n{LOG_DELIM}\n<the diary log>")
    else:
        wanted = (f"Produce exactly one document, the meeting note. Do not write "
                  f"a diary log. Emit the delimiter, then the note, and nothing "
                  f"else:\n\n{NOTE_DELIM}\n<the meeting note>")

    user = (
        f"Meeting of {when}. Date: {date}. Time: {time_s}.\n\n"
        f"The transcript below is the "
        + ("timestamped layout: one line per segment, "
           "`[h:mm:ss - h:mm:ss] SPEAKER_NN: text`. The times are real - use "
           "them for talk time per speaker, for where the weight sat, and to "
           "find the actual last five minutes."
           if stamped else
           "plain layout: one `[SPEAKER_NN]` block per turn, with no times. "
           "You therefore have no durations - say nothing about time rather "
           "than estimating it.")
        + f"\n\nSpeaker labels are diarisation output. Work out who is who from "
        f"the conversation where the evidence supports it, and leave a name out "
        f"when it does not - a wrong attribution is worse than a gap.\n\n"
        f"{wanted}\n\n"
        f"--- transcript ---\n\n"
        + ttxt.read_text(encoding="utf-8", errors="replace")
    )
    return system, user


def invoke_claude_api(cfg: dict, system: str, user: str) -> tuple[str, dict]:
    """One Messages API call, no tools. Returns (text, usage).

    This is the whole point of the backend: writing a note from a transcript is
    a single-shot job. The agentic path measured 1,647,669 input tokens for a
    ~24k-token task, because every turn resends the harness, the skill and the
    transcript. Here nothing is resent.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise NotConfigured(
            "anthropic SDK not installed - "
            ".venv/bin/pip install 'anthropic>=1.0'"
        ) from exc

    rc = cfg["report"]
    key = load_api_key(cfg)
    if not key:
        raise NotConfigured(
            "no ANTHROPIC_API_KEY - add it to _config/.env as "
            "ANTHROPIC_API_KEY=sk-ant-... (that file is gitignored) or export it"
        )

    client = anthropic.Anthropic(api_key=key,
                                 timeout=float(rc.get("timeout_seconds", 900)))
    kwargs = dict(
        model=rc.get("api_model") or "claude-sonnet-5",
        max_tokens=int(rc.get("api_max_tokens", 16000)),
        system=[{"type": "text", "text": system,
                 "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        thinking={"type": "adaptive"},
    )
    effort = rc.get("api_effort")
    if effort:
        kwargs["output_config"] = {"effort": effort}

    # Streaming: a note can run to several thousand tokens and max_tokens is
    # high, which is exactly the shape that trips non-streaming HTTP timeouts.
    with client.messages.stream(**kwargs) as stream:
        msg = stream.get_final_message()

    if msg.stop_reason == "refusal":
        raise RuntimeError(f"model declined: {getattr(msg, 'stop_details', None)}")
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    u = msg.usage
    usage = {
        "input": u.input_tokens,
        "output": u.output_tokens,
        "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
    }
    if msg.stop_reason == "max_tokens":
        raise RuntimeError(
            f"output hit max_tokens ({kwargs['max_tokens']}) - the note is "
            f"truncated; raise report.api_max_tokens"
        )
    return text, usage


def invoke_claude(cfg: dict, prompt: str) -> str:
    rc = cfg["report"]
    # With the context inlined there is nothing to look up, and every tool left
    # available is an invitation to spend another turn re-reading it.
    tools = "Write" if rc.get("inline_context") else "Read,Write,Edit,Glob,Grep"
    # Prompt goes over stdin, not argv: a long transcript as a single CLI
    # argument trips the kernel's MAX_ARG_STRLEN (~128 KB per argument) and
    # fails with "Argument list too long" well before reaching the
    # process-wide ARG_MAX. `claude -p` with no positional prompt reads it
    # from stdin instead.
    cmd = [rc.get("claude_bin", "claude"), "-p",
           "--permission-mode", "acceptEdits",
           "--allowedTools", tools]
    if rc.get("model"):
        cmd += ["--model", rc["model"]]
    r = lib.run_cmd(cmd, timeout=int(rc.get("timeout_seconds", 900)), cwd=str(cfg["root"]), input=prompt)
    if r.returncode != 0:
        msg = ((r.stderr or r.stdout) or "").strip()[:800]
        if any(m in msg.lower() for m in RATE_LIMIT_MARKERS):
            raise RateLimited(msg or f"claude exited {r.returncode}")
        raise RuntimeError(f"claude exited {r.returncode}: {msg}")
    return r.stdout


def invoke_ollama(cfg: dict, prompt: str) -> str:
    import urllib.request

    rc = cfg["report"]
    payload = json.dumps({
        "model": rc["ollama_model"],
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": 32768},
    }).encode()
    req = urllib.request.Request(
        rc["ollama_url"].rstrip("/") + "/api/generate",
        data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=int(rc.get("timeout_seconds", 900))) as resp:
        return json.loads(resp.read())["response"]


def write_delimited(text: str, note_path: Path, log_path: Path | None) -> None:
    """Write the documents a text-only backend returned.

    Shared by `ollama` and `claude-api`: neither has file tools, so the model
    returns delimited text and this module owns the writing. Refuses to write an
    empty note rather than leaving a stub that state would then mark complete.
    """
    if log_path is not None:
        note_text, log_text = split_delimited(text)
        log_path.write_text(log_text + "\n", encoding="utf-8")
    else:
        note_text = text.split(NOTE_DELIM, 1)[-1].split(LOG_DELIM, 1)[0].strip()
    if not note_text.strip():
        raise RuntimeError("model returned an empty note")
    note_path.write_text(note_text + "\n", encoding="utf-8")


def split_delimited(text: str) -> tuple[str, str]:
    if NOTE_DELIM not in text or LOG_DELIM not in text:
        raise RuntimeError("model response missing NOTE/LOG delimiters")
    _, rest = text.split(NOTE_DELIM, 1)
    note, diary = rest.split(LOG_DELIM, 1)
    return note.strip(), diary.strip()


# ------------------------------------------------------------ post-processing


def note_title(note: Path) -> str | None:
    """Prefer frontmatter `title:`, fall back to the first H1."""
    text = note.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^title:\s*[\"']?(.+?)[\"']?\s*$", text, re.MULTILINE)
    if m:
        return m.group(1).strip()
    m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def rename_with_slug(note: Path) -> Path:
    """Append a descriptive slug so the vault is browsable by name.

    Working files keep the bare timestamp; only the finished note gets a title.
    """
    title = note_title(note)
    if not title:
        return note
    slug = lib.slugify(title)
    if not slug:
        return note
    target = note.with_name(f"{note.stem} {slug}{note.suffix}")
    if target.exists() and target != note:
        return note
    note.replace(target)
    return target


def frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return ""
    parts = text.split("---", 2)
    return parts[1] if len(parts) >= 3 else ""


def fm_value(text: str, key: str) -> str:
    """Raw value of a frontmatter key, inline or block style.

    Deliberately reads to the next top-level key rather than to the next ']':
    the values here contain nested brackets ("[[Name]]"), so a non-greedy
    bracket match stops inside the first wikilink and captures nothing usable.
    """
    m = re.search(rf"^{key}:(.*?)(?=^\S|\Z)", frontmatter(text),
                  re.MULTILINE | re.DOTALL)
    return m.group(1) if m else ""


def frontmatter_people(text: str) -> set[str]:
    """Names the note itself declares as people, via participants:/mentioned:.

    This is what distinguishes a new colleague from a new topic. Relying on
    people.yaml alone files every unfamiliar person under Topics/.
    """
    names: set[str] = set()
    for key in ("participants", "mentioned"):
        names |= link_names(fm_value(text, key))
    return {n for n in names if n}


def learn_people(cfg: dict, names: set[str]) -> None:
    """Record newly seen people in people.learned.yaml.

    The same colleagues recur across every meeting, so this compounds: next
    time, the naming pass already knows them. Written to a separate file so the
    hand-authored people.yaml keeps its comments.
    """
    import yaml

    if not names:
        return
    merged = lib.load_people()
    known = {p["name"] for p in (merged.get("people") or [])}
    known |= set(merged.get("unconfirmed") or [])
    new = sorted(names - known)
    if not new:
        return

    path = cfg["p"]["config"] / "people.learned.yaml"
    learned = lib.load_yaml("people.learned.yaml", {})
    learned["unconfirmed"] = sorted(set(learned.get("unconfirmed") or []) | set(new))
    header = (
        "# Machine-written. Names the pipeline has seen but that are not yet in\n"
        "# people.yaml. Promote them into people.yaml (with aliases and a note)\n"
        "# once you know who they are - the naming pass gets better the more of\n"
        "# this is filled in. Safe to delete; it will be regenerated.\n"
    )
    path.write_text(header + yaml.safe_dump(learned, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    log.info("report: %d new name(s) recorded in people.learned.yaml: %s",
             len(new), ", ".join(new))


def create_stubs(cfg: dict, note: Path) -> int:
    """Create People/ and Topics/ notes for any wikilink that has no target.

    Done here rather than in the prompt because a dangling link is invisible in
    the editor but breaks the graph, and models forget.
    """
    text = note.read_text(encoding="utf-8", errors="replace")
    roster = {p["name"] for p in (lib.load_people().get("people") or [])}
    declared = frontmatter_people(text)
    people = roster | declared

    vault = cfg["p"]["vault"]
    existing = {p.stem for p in vault.rglob("*.md")}

    # Someone filed under Topics/ before we knew they were a person - e.g. they
    # were only mentioned in passing in an earlier meeting - gets moved now.
    for name in people:
        stray = cfg["p"]["vault_topics"] / f"{name}.md"
        target = cfg["p"]["vault_people"] / f"{name}.md"
        if stray.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            body = stray.read_text(encoding="utf-8", errors="replace")
            stray.replace(target)
            if "type: topic" in body:
                target.write_text(body.replace("type: topic", "type: person")
                                  .replace("tags: [topic]", "tags: [person]"),
                                  encoding="utf-8")
            log.info("report: moved %s from Topics/ to People/", name)

    created = 0
    for name in link_names(text):
        if not name or name in existing:
            continue
        is_person = name in people
        folder = cfg["p"]["vault_people"] if is_person else cfg["p"]["vault_topics"]
        folder.mkdir(parents=True, exist_ok=True)
        kind = "person" if is_person else "topic"
        (folder / f"{name}.md").write_text(
            f"---\ntype: {kind}\ntags: [{kind}]\n---\n\n# {name}\n\n"
            f"*Stub. Backlinks below show where this comes up.*\n",
            encoding="utf-8",
        )
        existing.add(name)
        created += 1
    if created:
        log.info("report: created %d stub note(s)", created)

    learn_people(cfg, declared - roster)
    return created


def harvest_tags(cfg: dict, note: Path) -> None:
    """Record any genuinely new tag in taxonomy.yaml so the next note reuses it
    instead of inventing a near-duplicate."""
    import yaml

    text = note.read_text(encoding="utf-8", errors="replace")
    raw = fm_value(text, "tags")
    if not raw:
        return
    used = {t.strip().strip("[]\"'- ") for t in re.split(r"[,\n]", raw) if t.strip(" []-\n")}
    used = {t for t in used if t}

    path = cfg["p"]["config"] / "taxonomy.yaml"
    tax = lib.load_yaml("taxonomy.yaml")
    known = {t for group in (tax.get("tags") or {}).values() for t in (group or [])}
    new = {t for t in used if t and t not in known}
    if not new:
        return
    tax.setdefault("tags", {}).setdefault("unsorted", [])
    tax["tags"]["unsorted"] = sorted(set(tax["tags"]["unsorted"]) | new)
    path.write_text(yaml.safe_dump(tax, allow_unicode=True, sort_keys=False), encoding="utf-8")
    log.info("report: %d new tag(s) recorded under `unsorted`: %s",
             len(new), ", ".join(sorted(new)))


# ------------------------------------------------------------------------- run


def report_one(cfg: dict, state: lib.State, stem: str,
               lock=None) -> tuple[Path, Path | None]:
    """Write one meeting's note. Safe to call from several threads at once.

    Everything expensive - the model call - runs unlocked; `lock` serialises the
    two things that are genuinely shared. `State` is one: it is safe across
    *processes* by merging on save, but its in-memory dict is not safe across
    *threads*. The other is the read-modify-write of `people.learned.yaml` and
    `taxonomy.yaml` in the post-processing, where two concurrent writers would
    each read the same file and the second would drop the first's names or tags.
    """
    lock = lock or contextlib.nullcontext()
    with lock:
        item = state.get(stem)
    tjson = cfg["p"]["transcripts"] / f"{stem}.json"
    ttxt, has_timings = transcript_for(cfg, stem)
    # Gate on the file this backend actually reads, not on the .json by habit.
    backend = cfg["report"]["backend"]
    needed = tjson if backend == "ollama" else ttxt
    if not needed.exists():
        raise FileNotFoundError(needed)
    if not has_timings and backend != "ollama":
        log.info("report: %s has no timestamped transcript, using %s",
                 stem, ttxt.name)

    start = None
    if item.get("meeting_start"):
        start = dt.datetime.fromisoformat(item["meeting_start"])
    start = start or lib.meeting_start(stem)
    stamp = start.strftime("%Y-%m-%d_%H%M") if start else stem

    # The diary log is opt-in. It is written in the first person, so a
    # misattributed remark stops reading as an open question and starts reading
    # as something the author did or thought. Speaker attribution is not
    # reliable enough for that; the note carries its own hedging discipline.
    want_log = bool(cfg["report"].get("write_log", True))

    cfg["p"]["vault_meetings"].mkdir(parents=True, exist_ok=True)
    note_path = cfg["p"]["vault_meetings"] / f"{stamp}.md"
    log_path = None
    if want_log:
        cfg["p"]["logs"].mkdir(parents=True, exist_ok=True)
        log_path = cfg["p"]["logs"] / f"{stamp}_log.md"

    if backend == "claude-api":
        system, user = build_api_messages(cfg, stem, ttxt, start, want_log)
        text, usage = invoke_claude_api(cfg, system, user)
        log.info("report: %s tokens in=%d cache_write=%d cache_read=%d out=%d",
                 stem, usage["input"], usage["cache_write"], usage["cache_read"],
                 usage["output"])
        write_delimited(text, note_path, log_path)
    elif backend == "claude":
        prompt = build_prompt(cfg, stem, tjson, ttxt, note_path, log_path, start)
        invoke_claude(cfg, prompt)
        missing = not note_path.exists() or (want_log and not log_path.exists())
        if missing:
            raise RuntimeError(
                f"expected outputs missing (note={note_path.exists()}"
                + (f", log={log_path.exists()}" if want_log else "")
                + ") - check the skill is installed at "
                "~/.claude/skills/meeting-minutes/SKILL.md"
            )
    elif backend == "ollama":
        prompt = build_prompt(cfg, stem, tjson, ttxt, note_path, log_path, start)
        write_delimited(invoke_ollama(cfg, prompt), note_path, log_path)
    else:
        raise ValueError(f"unknown report backend: {backend}")

    # Serialised: create_stubs/harvest_tags read a shared yaml, modify it and
    # write it back. Sub-second next to a three-minute model call.
    with lock:
        create_stubs(cfg, note_path)
        harvest_tags(cfg, note_path)
        note_path = rename_with_slug(note_path)
    return note_path, log_path


def run(cfg: dict, state: lib.State, only=None, limit=None, force=False, dry=False) -> int:
    pending = []
    exhausted = []
    for stem, item in state.items().items():
        if only and not only(stem):
            continue
        if "transcribe" not in item.get("completed", []):
            continue
        if "report" in item.get("completed", []) and not force:
            continue
        if lib.exhausted(cfg, state, stem, force):
            exhausted.append(stem)
            continue
        pending.append(stem)

    if exhausted:
        log.info("report: skipping %d meeting(s) that keep failing "
                 "(max_retries); --force to try again: %s",
                 len(exhausted), ", ".join(exhausted[:5])
                 + (" ..." if len(exhausted) > 5 else ""))

    if not pending:
        log.info("report: nothing pending")
        return 0

    # An uncapped run drains a whole rate-limit window in minutes, which is a
    # problem when the same account is also being used interactively. An
    # explicit --limit wins; null in config.yaml means no cap.
    cap = cfg["report"].get("max_per_run")
    if limit is None and cap:
        limit = int(cap)
        if len(pending) > limit:
            log.info("report: %d pending, capped at %d this run (report.max_per_run)",
                     len(pending), limit)

    # Circuit breaker. `RateLimited` covers the quota case, but a systemic
    # non-quota break - a missing skill file, a prompt the CLI rejects outright,
    # a bad edit to this stage - fails in about a second per meeting and has no
    # such guard. Uncapped, that marches through the entire queue marking every
    # meeting failed and burying the one real cause under hundreds of identical
    # errors. Consecutive rather than total, because a couple of genuinely bad
    # transcripts scattered through a queue is not the same signal as everything
    # failing back to back.
    breaker = cfg["report"].get("max_consecutive_failures")
    breaker = int(breaker) if breaker else 0

    queue = sorted(pending)
    # `limit` caps ATTEMPTS, not successes - see above - so slicing the queue is
    # the same thing the old in-loop counter did, and survives being run out of
    # order by several workers.
    if limit:
        queue = queue[:limit]

    if dry:
        for stem in queue:
            log.info("report: %s", stem)
        return len(queue)

    # Notes are written concurrently. Each one is a `claude -p` subprocess that
    # spends minutes waiting on the network, so this is a queue of blocked I/O,
    # not of computation - threads are the right tool and the GIL is irrelevant.
    # One lock covers State (safe across processes, not across threads) and the
    # shared yaml the post-processing rewrites.
    jobs = max(1, int(cfg["report"].get("jobs") or 1))
    if jobs > 1 and len(queue) > 1:
        log.info("report: %d meeting(s), %d at a time", len(queue), jobs)

    lock = threading.Lock()
    pending_iter = iter(queue)
    inflight: dict = {}
    done = consecutive = 0
    blocked = False

    def submit_next(pool) -> bool:
        try:
            stem = next(pending_iter)
        except StopIteration:
            return False
        log.info("report: %s", stem)
        inflight[pool.submit(report_one, cfg, state, stem, lock)] = (stem, time.time())
        return True

    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="report") as pool:
        for _ in range(jobs):
            if not submit_next(pool):
                break

        while inflight:
            finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in finished:
                stem, t0 = inflight.pop(fut)
                try:
                    note_path, log_path = fut.result()
                except StageBlocked as exc:
                    # Deliberately no state.fail(): nothing is wrong with this
                    # meeting, and everything still queued would fail the same
                    # way. Stop feeding the pool and let what is in flight land.
                    if not blocked:
                        why = ("account limit reached" if isinstance(exc, RateLimited)
                               else "backend not configured")
                        log.warning("report: stopping stage, %s: %s", why, exc)
                    blocked = True
                    continue
                except Exception as exc:  # noqa: BLE001
                    log.error("report: %s FAILED: %s", stem, exc)
                    with lock:
                        state.fail(stem, "report", exc)
                    consecutive += 1
                    if breaker and consecutive >= breaker and not blocked:
                        log.error("report: stopping stage after %d consecutive "
                                  "failures (report.max_consecutive_failures) - "
                                  "this looks systemic, not per-meeting", consecutive)
                        log.error("report: last error was: %s", exc)
                        blocked = True
                    continue
                with lock:
                    state.done(stem, "report", time.time() - t0,
                               note_path=str(note_path),
                               log_path=str(log_path) if log_path else None)
                log.info("report: %s -> %s", stem, note_path.name)
                consecutive = 0
                done += 1

            if not blocked:
                for _ in range(len(finished)):
                    if not submit_next(pool):
                        break

    if blocked:
        left = len(queue) - done
        log.warning("report: %d meeting(s) left for the next run", max(left, 0))
    return done
