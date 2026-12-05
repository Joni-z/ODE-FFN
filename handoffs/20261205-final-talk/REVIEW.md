# Review: 7-minute final presentation slides

5 Dec 2026 · Coordinator: Claude · Worker: Claude Fable (Orca `ctx_46eb3707984a`) · **Accepted with edits**

- **Read:** all 10 rendered slides, the decisions in the round report; `check_numbers.py` reran inside `build.sh`: 43 macros, 89 table cells and 4 image strips match their sources.
- **Edits by the coordinator:** the ranking chart's axis now starts at 22 so the gap between native and K1-4x is visible; the broken-symmetry row names its targets (Ring8, W25, W50); PNGs re-rendered at 300 dpi.
- **Accepted decisions:** two ODE solves around SiLU in the diagram, as in `ffn.py`; the C8 projection row reads 'met at 20k' with the overall verdict 'not supported'.

## Round 2 (5 December)

Claude (`ctx_7081285d358b`) · **Accepted.** Nine charts split into standalone LaTeX sources and rendered at 300 dpi; `deck-spec.json` (inch layout, editable text and tables, chart images, speaker notes from the Google Doc script) builds `talk.pptx` with python-pptx and is the source for the Google Slides deck. The worker could not open the deck in PowerPoint; the coordinator checks the Google Slides render.

## Round 3 (6 December)

Claude (`ctx_bb8d89197aa1`) · **Accepted with edits.** Rebuilt on brief v2: 11 main and 3 backup slides, 19 LaTeX chart PNGs, speaker notes on all main slides, numbers checked (47 macros, 204 table cells). Coordinator edits: two titles shortened to one line; the broken-symmetry row names Ring8, W25 and W50. The beamer deck was dropped.
