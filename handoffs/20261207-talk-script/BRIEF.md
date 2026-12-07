# 7-minute English talk script for the final deck

7 December 2026 · Implementer: Antigravity · Reviewer: Claude · Deck: the user's final `ZhizheZhang.pptx` (authoritative)

## Goal
Write `presentations/talk-script.md`: a spoken English script for the 11-slide final deck that takes about 7 minutes to say. Keep it short and clear, not academic.

## Context
- `handoffs/20261207-talk-script/deck-text.md` is the full text of the final deck: every slide's visible text and its speaker notes. This deck is the only source. The user finished it by hand, so it takes precedence over every other file in the repository, `presentations/*.py` and `deck-spec.json` included.
- The talk is for the user's professor and an independent-study audience. The speaker is the student, Zhizhe Zhang.

## Scope
- Create only `presentations/talk-script.md`.
- Do not edit, rebuild or touch anything else. In particular, leave `presentations/talk.pptx`, the generator scripts, everything under `reports/`, and `AGENTS.md` alone. Do not commit or push.

## Requirements
1. **Length.** 880–950 spoken words in total, about 7 minutes at 130 words per minute. Give each slide a time budget: title 0:15, motivation 0:45, the four ablation slides about 0:35 each, effective step 0:50, factored MLP 0:45, the two Ring8 slides about 0:40 each, findings 0:30. Adjust by a few seconds if needed.
2. **Style.** Plain spoken English with short sentences, one idea per sentence. Use "we". Avoid jargon where a plain word works, and leave out equations beyond what the slide shows (say "y prime equals P y" in words, at most once). Include a one-sentence transition into the next slide at the end of each slide.
3. **Faithful to the deck.** Follow the slide order and each slide's message exactly. Do not add claims, experiments or numbers that are not on the slide or in its notes. Use only numbers that appear on the slides, and use few of them, the key ones. Specific rules:
   - Slide 3 (Taylor order): say that higher Taylor orders do not improve FID, so we keep one Euler step. Do not read out FID values for the individual orders.
   - Slides 5 and 8 state the FFN learning rates. Say this once, briefly, as the slide does, without justifying or discussing it.
   - Slide 8: say our deployed MLP *matches* SwiGLU (24.234 vs 24.304). Never say "beats" or "outperforms". Stress that the comparison is fair (matched training budget and evaluation) and the advantages: 26.5% fewer inference parameters and 60.9% fewer FFN operations per token. Do not list drawbacks.
   - Slides 9–10 are a side finding, introduced after the main result ("Beyond the main line..."). Keep the deck's wording: rotation averaging helps all four models; the evidence for a symmetry effect of sharing is mixed (lower rotation error at only 11 of 16 checks). Do not claim more than that.
   - Slide 11: the three findings as on the slide, then the next step from the notes and "Thank you."
4. **Format.** A title line, then one line giving the total word count and estimated time. Then, for each slide, `## Slide N · <slide title> (m:ss–m:ss)` followed by the script paragraph(s). Leave out stage directions, except an optional "[point to chart]" where a gesture helps.

## Acceptance checks
- Count the words with `wc -w` on the script body (excluding headings) and report the count per slide and in total. The total must be 880–950.
- Every number in the script appears in `deck-text.md`. List the numbers you used.

## Stop conditions
If a slide's message is unclear or the notes contradict the visible slide text, follow the visible slide text and list the conflict under Notes. If you cannot write the file, stop with `STATUS: BLOCKED`.

## Approvals
Writing this one file only. Running training or jobs, and editing any other file, is not approved.
