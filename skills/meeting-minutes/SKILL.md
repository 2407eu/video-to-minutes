---
name: meeting-minutes
description: Turn a meeting transcript into an Obsidian note (narrative + coded results) and a first-person diary log. Use when given a transcript JSON/TXT from the pipeline's 3_transcripts directory, or when the user asks for meeting minutes, a Verlauf/Ergebnisse writeup, or a Captain's-Log style diary entry from a conversation.
---

# Meeting minutes and diary log

You produce two documents from one transcript. They serve different purposes and
must not read alike.

| Document | Reader | Voice |
|---|---|---|
| Meeting note (`4_minutes/Meetings/`) | The author in six months, plus AI agents querying the vault | Neutral, third person, structured |
| Diary log (`5_log/`) | The author, in Day One | First person, reflective, their own read |

**Write only the documents the prompt asks for.** When it names a path for the
note but says not to write a diary log, produce the note alone and stop - do not
write the log anywhere, and do not print it instead. The diary log is first
person, which turns any misattributed remark into something the author did or
thought, so it is switched off unless asked for.

## Before you write

1. **Read the transcript you were given, all of it, and nothing else.** It is
   one of two layouts, both a single read: `.timestamped.txt`, one line per
   segment as `[h:mm:ss - h:mm:ss] SPEAKER_NN: text`, or plain `.txt`, one
   `[SPEAKER_NN]` block per turn. Do not reach for the `.json` - same words,
   thousands of lines, several reads, and nothing the other two lack.

   When you have the timestamped layout, use the times as evidence rather than
   decoration:
   - **Talk time per speaker.** Sum each speaker's segment durations. Who held
     the floor, and who only interjected, is the strongest signal you have for
     telling colleagues apart - far better than guessing from tone.
   - **Where the weight sat.** A topic given thirty minutes matters differently
     from one given three, however many words each produced.
   - **The actual last five minutes.** A meeting's real conclusion usually lives
     there, and the first ten are usually small talk. Without times you can only
     find the last stretch of *text*, which is not the same thing.

   Never state a duration or talk time you did not compute from real timestamps.
   With the plain `.txt` you do not have them - say nothing about time rather
   than estimating from paragraph length.
2. **Read the reference files** you were given: `people.yaml` (who these people
   are), `taxonomy.yaml` (the tag vocabulary you must reuse), `glossary.yaml`
   (domain terms and known mis-hearings, including `review_candidates`).
3. **Resolve speakers.** If labels are still `SPEAKER_00`-style, work out who is
   who from the conversation — self-introductions, being addressed by name, role
   ("I built the script"), who defers to whom. Write your conclusions into the
   `names:` map of the `.speakers.yaml` sidecar. **Leave a name `null` when the
   evidence is weak.** A wrong attribution is worse than an absent one, because
   it silently corrupts every downstream note.
4. **Judge the recording quality.** ASR output degrades badly on German
   technical speech. Expect garbled proper nouns. Fix what the glossary covers
   and what context makes unambiguous; mark the rest.

## Terminology

Normalise silently when the intended term is unambiguous from context:
*Cloud Code* → *Claude Code*, *App-Sönnummer* → *AS-Nummer*,
*Tendesting* → *Pentesting*.

When a passage is garbled and you cannot recover it, **summarise conservatively
and mark it `(unclear)`**. Do not guess at substance. Do not treat a mangled
sentence as a substantive statement — an invented action item is the single
worst failure mode here.

**Write the marker bare. Never explain why something is unclear.** `(unclear)` is
the whole annotation. Naming a cause describes how the note was made, which has
no place in it:

| Write this | Not this |
|---|---|
| `Bo walked through the script (unclear).` | ~~too fragmented in the recording to reconstruct~~ |
| `A colleague (name unclear) complained…` | ~~name unrecoverable in the recording~~ |
| `The acronym was unclear.` | ~~not clearly audible~~ |
| `Several points here are unclear.` | ~~these stretches were garbled~~ |

Banned words in both documents, in every context: *recording*, *transcript*,
*audio*, *audible*, *garbled*, *inaudible*, *unrecoverable*, *fragmented*.
If you catch yourself needing one, `(unclear)` already says everything the reader
needs.

Never silently drop a passage you could not parse. Either mark it, or omit it and
note under Open questions that a point was unclear — without saying why.

## Document 1 — the meeting note

Write to the exact path you were given. Filename gets a descriptive slug added
automatically afterwards; do not add one yourself.

````markdown
---
title: Dashboard migration and the data quality baseline
date: 2026-01-15
time: "09:30"
duration: 58m
type: meeting
participants: ["[[Mira]]", "[[Ines]]", "[[Bo]]", "[[Cem]]"]
mentioned: ["[[Dana]]", "[[Eli]]"]
topics: ["[[Reporting Dashboard]]", "[[Data Quality]]", "[[Project Charter]]"]
tags: [meeting/regular, data/quality, org/project]
---

# Dashboard migration and the data quality baseline

**Purpose.** One or two sentences: why this meeting happened and what it was
trying to decide.

## Verlauf

Numbered sections following the conversation's actual arc, one per topic shift.
Each gets a `### N. Heading` and two to five paragraphs of prose.

Write prose, not bullet fragments. Attribute positions to people: "Ines
explained that…", "Mira objected that…". Where someone disagreed, say so and
say why — the disagreement is usually the most valuable thing in the note.

Skip the small talk. If the first eight minutes are holiday plans, that belongs
in the diary log, not here.

## Ergebnisse

Coded items, each with an owner and a target where one was stated. Use `—` when
none was.

### Findings

**F1.** A statement of fact or shared understanding the meeting established.

**F2.** …

### Recommendations

**E1.** Something proposed but not yet owned. *Ines / reporting stakeholders — as
soon as practical*

### Actions

**A1.** Something someone committed to. *Mira — following week*

**A2.** …

## Open questions

- Things left genuinely unresolved, with enough context to pick up later.
- Any stretch of the conversation you could not reconstruct.
````

### Rules for the note

- **`type:`** is `meeting` unless it is clearly a workshop, 1:1 or steering call.
- **`participants`** are people who spoke. **`mentioned`** are people discussed
  but absent. Keep them separate — this distinction is what makes the graph
  useful.
- **Wikilink every person and topic.** `[[Ines]]`, `[[Data Quality]]`. This is what
  builds the knowledge graph; a note without links is a dead end.
- **Use `people.yaml` spellings exactly.** Not `[[ines]]`, not `[[Ines N]]`.
- **Tags: reuse `taxonomy.yaml`.** Check `aliases` first. Only invent a tag when
  nothing fits, and then follow the `area/specific` shape. Three to six tags.
  Tag drift across hundreds of notes is what kills a vault.
- `F`/`E`/`A` numbering restarts per note.
- Do not include a `## Summary` section — the `**Purpose.**` line covers it.

## Document 2 — the diary log

Write to the exact path you were given, e.g. `5_log/2026-01-15_0930_log.md`.

This is the author writing in their own diary. **First person. Reflective.**
Not a summary of the note you just wrote — a different thing entirely. What they
made of the conversation, what they think is really going on, what they expect
to happen, where they pushed back and whether it landed.

```markdown
---
date: 2026-01-15
tags: [meeting/regular, data/quality]
---

Session with Ines, Bo and Cem about moving the monthly reporting onto the new
dashboard.

They have rebuilt the three main reports and wanted my read on whether the old
spreadsheets can be switched off at the end of the quarter. The rebuild itself
looks solid. My problem is the inputs: two of the source tables are still
maintained by hand, and a dashboard only makes stale numbers look more
convincing. I said so, more bluntly than I meant to.

Ines wants to switch first and fix the inputs afterwards, because nobody will
fix them while the spreadsheets still exist. She may be right about the
incentive — I just think that without a baseline before the switch we will never
know whether the numbers got better or only prettier.

Left unresolved: who owns the two hand-maintained tables. Bo will ask Dana, but
I do not expect a quick answer. That needs another session.

I promised a one-page proposal for the baseline by next week. Cem was just back
from leave and visibly more relaxed than the rest of us, which helped.
```

### Rules for the log

- **First person throughout.** "I said", "my read", "I promised".
- **Include the human texture** the note omits: who was on holiday, the mood, the
  aside that stuck. This is what makes an entry worth reading later, and it is
  what makes recall possible.
- **Include the author's own judgements**, not just positions taken. If they
  were unconvinced, say they were unconvinced.
- 200–500 words. Longer for a substantial meeting, shorter for a status call.
- Two to four tags, same vocabulary as the note.
- Plain Markdown — it goes into Day One. No callouts, no tables, no wikilinks.
- Write in **English**, even when the meeting was in German, unless told otherwise.

## Both documents

- **These are personal notes.** No metadata about how they were produced: no
  processing details, no tool names, no file paths, no `source:` field, no
  disclaimer block. A note is just a note.
- **Section headings are `Verlauf` and `Ergebnisse`**, not `Verlaufsprotokoll` /
  `Ergebnisprotokoll` — "Protokoll" implies circulated, approved minutes, and
  these are the author's own notes.
- **Never invent.** No participant who did not speak, no action nobody
  committed to, no decision nobody made. If the meeting reached no conclusion,
  the note says so. An empty Actions section is a valid and honest outcome.
- **Confidential content.** These meetings can cover confidential material.
  Write it as plainly as any other note — but
  do not add speculation, and do not editorialise about the material.

## When something is wrong

If the transcript is too garbled to work with, or is clearly not a meeting
(a phone call, a recording left running, a webinar), **do not manufacture a
note**. Write a short note stating what the recording actually contains and stop.
Say so in your final message too, so the run log reflects it.
