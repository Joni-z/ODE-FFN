STATUS: DONE

## Changes

- Created `docs/report4/ode-properties/literature.md`: one table row per question (known, source, ours, confidence), the search method, 21 checked references, and a "Not verified" section.
- Created `handoffs/20261202-odeprop-literature/round-1-report.md` (this file).
- Nothing else changed. No commit, push, merge, SSH, training or helper agent.

## Checks

The brief names no commands. What was run, in the worktree unless stated:

- `git status --short` → exit 0, only the two new files are untracked.
- Each of the 21 references: `curl` of `https://arxiv.org/abs/<id>` in this session, exit 0, title, authors and abstract parsed from the page and compared with the entry. PDF text read with `pdftotext` for 2007.15386, 1811.00995, 1904.01681, 1907.12998, 1805.09585, 1802.06509, 2411.09339, 1912.03579 and 2002.05202, where the quote is not in the abstract.
- `grep -o "\[[0-9]*\]" literature.md | sort -u` → citations [1] to [21], each with a reference entry.
- `wc -w literature.md` → 1,603 words.
- Failed fetches: `https://export.arxiv.org/api/query` returned 403; `https://link.springer.com/book/10.1007/978-3-540-78862-1` returned a client challenge page (3,038 bytes, no content).

## Questions

None.

## Notes

- **Result in one line.** P1 to P7 are known results or elementary consequences of textbook mathematics. Not found in the searches: a flow inside the FFN hidden layer, SwiGLU read as an ODE step, the per-step determinant rule for multi-step maps, the `diag(P)` intervention, and a `w × w` operator traded against width in a diffusion transformer.
- **Closest prior work to cite.** Ott et al. for S1 and the step threshold; Behrmann et al. for `h‖P‖ < 1`; Rousseau and Fablet for the fold scan (they map negative Jacobian determinants in trained 2-D ResNets); Arora et al., ExpandNets and Zhang et al. (2024) for P1 and P7; Chen and Duvenaud (hollow Jacobians) for P4.
- **Deviation: length.** `literature.md` is about two and a half pages, not two. The brief asks for title, authors, venue, year, URL and a quote per citation; I cut ten marginal references (DO-Conv, a second ViT reparameterization paper, Neural ODEs, VPNets, NICE, Zhong et al., Universal Transformers, DEQ, Dauphin et al., Gerber) to get there. All ten were opened and can be restored.
- **Unverified.** Hairer, Nørsett and Wanner (source of P5) could not be opened, so P5 still lacks a checked citation with a page number. No textbook source was opened for Hadamard's theorem, mapping degree or the isotopy argument of P3.
- **Venues.** A venue is given only where the arXiv page states it. ICLR 2021 for Ott et al. comes from a search listing, not an opened page.
- **Search limits.** Nine web searches and arXiv pages only. No citation-graph search, no non-arXiv venues. "Not found" claims carry medium confidence at best.
- **Scratch files.** Downloaded PDFs are in the session scratchpad, outside both checkouts.
- Compute: local, about 45 HTTP requests. No jobs.
