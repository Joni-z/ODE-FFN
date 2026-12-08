STATUS: DONE

## Changes
- Created `handoffs/20261208-script-en-sync/output-talk-script.docx` from `input-talk-script.docx` by editing existing runs in place (preserving fonts, sizes, colors, and paragraph styles) for the modified English slides:
  - Updated `Total:` line (`p[1]`) from `931 words (~7.2 minutes at 130 words per minute)` to `1120 words (~8.6 minutes at 130 words per minute)`.
  - Updated Slide 1 (`p[3]`), Slide 3 (inserted new first body paragraph using `Normal` style before existing `p[7]`, and updated existing Slide 3 body paragraph), Slide 4, and Slide 7 (preserving the soft line break `<w:br/>` before `Why?` to match the Chinese paragraph).
  - Left Slides 2, 5, 6, 8, 9, 10, and 11 unchanged after verifying sentence-by-sentence equivalence with the untouched Chinese paragraphs.
  - Left all 11 English slide headings/timestamps and all 25 paragraphs from `中文稿` onward untouched.
- Created `handoffs/20261208-script-en-sync/english-new.md` containing the exact text of the output `.docx` English part (paragraphs 0–24, joined by blank lines, matching `chinese-current.md`).
- Created `handoffs/20261208-script-en-sync/round-1-report.md` (this report).

## Checks
1. Verification script loading both `input-talk-script.docx` and `output-talk-script.docx` and `english-new.md`:
   - Command: `/private/tmp/claude-501/-Users-mr-z-Projects-ODEFFN/f54498bf-6446-47cc-9315-dd766610b082/scratchpad/docxenv/bin/python` verification script (inline)
   - Exit code: `0`
   - Key output:
     - `Chinese check PASSED: all 25 paragraphs from '中文稿' onward are identical (text and XML).`
     - `Headings check PASSED: all 11 slide headings and timestamps unchanged.`
     - `Formatting check PASSED: title, Total line, headings, and body paragraph styles/runs preserved.`
     - `english-new.md check PASSED: exact match with output docx English paragraphs.`
     - Per-slide English word counts:
       - Slide 1 · FFN for Diffusion Model   0:00–0:15: 46 words (was 38)
       - Slide 2 · Motivation   0:15–1:00: 103 words (unchanged)
       - Slide 3 · Taylor order   1:00–1:35: 96 words (was 91; 2 body paragraphs: 17 + 79)
       - Slide 4 · Nonlinearity   1:35–2:10: 167 words (was 79)
       - Slide 5 · Operator structure   2:10–2:45: 92 words (unchanged)
       - Slide 6 · Parameter sharing   2:45–3:20: 76 words (unchanged)
       - Slide 7 · Effective step   3:20–4:10: 193 words (was 105)
       - Slide 8 · Factored MLP   4:10–5:00: 89 words (unchanged)
       - Slide 9 · Stage sharing   5:00–5:40: 86 words (unchanged)
       - Slide 10 · Ring8 symmetry   5:40–6:25: 96 words (unchanged)
       - Slide 11 · Findings   6:25–7:00: 76 words (unchanged)
       - **Total: 1120 words (~8.6 minutes at 130 words per minute)** (was 931 words / ~7.2 minutes)

## Questions
None.

## Notes
### Ambiguities, typos, and translation choices
1. **Slide 1 — stray quotation mark before pasted English sentence:** The Chinese reads `"Our idea is to investigate whether an ODE-inspired design works effectively under a flow matching objective.` with an unmatched leading `"`. Kept the user's English sentence verbatim and dropped the stray quote. Also translated `一步步化简成一个普通的 MLP，最后再分享一个旁线发现` as `We will simplify this block step by step into a plain MLP, and finally share one side finding.` to reflect `一步步` and `最后再`.
2. **Slide 3, paragraph 1 — typo and `泰勒级数`:** The Chinese reads `包含泰勒级数，nonlineartiy q，structure of P还有shared parameters。` Fixed the spelling typo `nonlineartiy` -> `nonlinearity`. Translated `泰勒级数` literally as `the Taylor series` (noting that Slide 2's transition, Slide 3's heading, and Slide 3 paragraph 2 refer to `泰勒阶数` / `Taylor order`).
3. **Slide 4 — equations and `起作用的矩阵`:** `y′ = P q(y)` and `e^P` appear for the first time on Slide 4; rendered them in spoken words as `y prime equals P q of y` and `e to the P`, and kept the paired `y′ = P y` in spoken words (`y prime equals P y`) so the transition clause reads smoothly aloud. Translated `起作用的矩阵会随输入变化` as `the effective matrix varies with the input`.
4. **Slide 7 — equations, elliptical phrasing, line break, and dropped transition:**
   - First occurrences `I + P` and `(1 + p) 乘以 w` were written in spoken words as `I plus P` and `one plus p, times w`.
   - `所以同样的梯度，在比单个权重走得更远的同时，使得本来就大的方向上走得更多。` omits the explicit subject across both clauses; translated in spoken order as `So for the same gradient, it moves farther than a single weight, and at the same time moves more along directions that are already large.`
   - Preserved the `<w:br/>` soft line break inside the single Slide 7 paragraph before `Why?` to match Chinese `p[40]`.
   - Translated `训练完这些因子直接合并掉` as `and after training we simply merge these factors away`, and omitted the old English transition to Slide 8 because it is absent in the user's Chinese.
5. **Stage gestures:** No bracketed gestures (such as `【指左图】`) were present in the Chinese script.
6. **Pacing note:** Because the user substantially expanded Slides 4 and 7 in Chinese, the updated English total grew from 931 words (~7.2 min) to 1120 words (~8.6 min at 130 wpm), while the existing slide timestamps were kept unchanged per Requirement 3.
