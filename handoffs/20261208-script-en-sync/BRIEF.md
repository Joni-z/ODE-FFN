# Update the English talk script to match the user's Chinese script (in the Word file)

8 Dec 2026 · Implementer: Antigravity · Reviewer: Claude

## Goal
In the Word file, rewrite the English part so that each slide says what the user's edited Chinese part says. The Chinese part stays exactly as it is.

## Context
- `handoffs/20261208-script-en-sync/input-talk-script.docx`: the user's current Word script, copied from their MacBook. Paragraphs 0–23 are the English part: a title, a "Total:" line, then `Slide N · <title>   m:ss–m:ss` headings, each followed by one or more text paragraphs. Paragraph 24 onward is the Chinese part ("中文稿", then `第 N 页 · ...` headings and text). The user edited the Chinese part by hand; it is the authority.
- `handoffs/20261208-script-en-sync/chinese-current.md`: the same Chinese part as plain text, for reading.
- Python with `python-docx`: `/private/tmp/claude-501/-Users-mr-z-Projects-ODEFFN/f54498bf-6446-47cc-9315-dd766610b082/scratchpad/docxenv/bin/python`.

## Scope
- Write `handoffs/20261208-script-en-sync/output-talk-script.docx`, the updated file, and `handoffs/20261208-script-en-sync/english-new.md`, the new English text as plain text for review.
- Do not modify the input file or any other file in the repository. Do not commit or push.

## Requirements
1. **Faithful.** For every slide, the English says what the Chinese says, sentence by sentence, in the same order. Add nothing and drop nothing. Keep every number exactly as in the Chinese. Keep technical terms in English (FID-50K, SwiGLU, ODE, Euler, ISRU, P, q, y′ = P y). Where the Chinese writes an equation, say it in words the first time ("y prime equals P y").
2. **Spoken English.** Short, plain sentences for a live talk, not academic prose. Keep the bracketed gestures such as 【指左图】 as "[left chart]" or "[right chart]".
3. **Structure.** Keep the English slide headings and time stamps unchanged, and keep the number of slides. Replace only the text paragraphs under each English heading. If a Chinese slide has more paragraphs than its English one, add paragraphs under that heading using the same paragraph style as the existing English body paragraphs.
4. **Chinese untouched.** In the output, the text of every paragraph from "中文稿" onward is identical to the input. Check this in code and report the result.
5. **Formatting.** Keep the existing fonts, sizes and styles. Edit the runs of the existing paragraphs; do not rebuild the document.
6. **Total line.** Update the "Total:" line to the new English word count and the time at 130 words per minute, for example "Total: 980 words (~7.5 minutes at 130 words per minute)".

## Acceptance checks
- A script that loads both files and prints, per slide, the English word count, and confirms the Chinese paragraphs are identical (exit 0).
- `english-new.md` has the same text as the output's English part.

## Report
Report in the handoff format (STATUS / Changes / Checks / Questions / Notes): word count per slide and in total. List every place where the Chinese was ambiguous and how you translated it.
