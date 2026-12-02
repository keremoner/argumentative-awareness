# AI brief: read this first

[[Finalization plan]] · [[Results selection]] · [[Michael]] · [[AI prompts]]

This file orients an AI assistant (or a new collaborator) before it works on the project. Read it fully, then read the documents listed for your task type below. Do not start work from memory of earlier sessions: the documents here are the current state.

## The project in one paragraph

Fang et al. (CogSci 2026, *Selective Truths*) model persuasion without lying in the Rational Speech Act (RSA) framework. A speaker describes clinical-trial outcomes with quantifiers ("some", "most", …) and may choose true descriptions selectively to push the listener's estimate of θ (treatment effectiveness) up or down. Their *credulous* listener assumes an informative speaker. Their *vigilant* listener considers persuasion from the start. This project asks the question that comes first: **how can a listener who trusts by default come to suspect persuasion at all?** The credulous listener scores each utterance by how unexpected it is under its own model of a cooperative speaker and accumulates the excess into a suspicion score. When the score crosses a threshold c, the listener switches to vigilant interpretation (the *switching listener*). Two notions of "unexpected" are compared (surp1, surp2). Results are simulations only; there is no human data.

## Who it is for, and the status

- **Deliverable:** a final project report for Nick (UvA ILLC), with a main text structured and sized like a CogSci paper (about 6–8 pages; shorter is better) plus appendices for the detail (5–15 pages total, not strict). Source: `docs/report.typ` (Typst).
- **Supervisor:** Michael Franke. His feedback is in [[Michael]]. He called the core proposal excellent and potentially publishable.
- **Possible later track:** a CogSci 2027 paper or a technical venue. Not committed.
- **Where we are and what's next:** the "Where things stand" section at the top of [[Finalization plan]].

## Naming (most common source of errors)

The report and the code use different names. **Always use the report names in prose; use the code names only when touching code or data.**

| Report | Code / parquet | Meaning |
|---|---|---|
| surp1 | `surp2`, columns `surp2_*` | one-step predictive surprisal, centred |
| surp2 | `sus_1`, columns `sus1_*` | posterior-averaged conditional surprisal, centred |
| sus(t) | running mean | suspicion score used by the sequential test |
| $L_1^"cred"$, $L_1^"vig"$ | credulous / vigilant listener | Fang's credulous and vigilant listeners |
| ψ ∈ {pers⁻, inf, pers⁺} | `psi` | speaker goal: persuade down, inform, persuade up |
| study A / B / C / D | `switching_A` / `switching_B` / `switching_Fcred` / `switching_Fvig` | S1 speaker / S2 modelling the switching / credulous / vigilant listener |

The code's old `surp1` (which uses the heard utterance twice) is dropped from all writing. Never call the scores "prior/posterior predictive" or "predictive checks". Michael found that confusing, and the citation audit found it inaccurate. The mapping to parquet columns is `SC_PREFIX` in `experiments/report_figures.py`.

Fixed values: α = 3 (Fang's speaker rationality), c = 3.5 (about 3% false alarms by round 150 for both scores), T = 150 rounds, m = 7 (world size of Fang's earlier write-up; the published version uses 5).

## Documents and which one wins

| Document | What it is | Authority |
|---|---|---|
| [[Results selection]] | The story, RQs, which result goes where, the open analyses | **Source of truth for what the report argues and shows** |
| [[Finalization plan]] | Order of work, step checklists, dated decisions, open decisions | Source of truth for what to do next |
| [[Michael]] | Michael's emails and comments, verbatim | The supervisor's own words. Do not edit them; add new exchanges at the bottom |
| `CogSci structure.md`, `Outline.md` | Outputs of plan Steps 1 and 2 (once they exist) | The outline governs `report.typ`'s structure |
| `report-reviewed-by-Michael.pdf` | The report version Michael commented on (Nov 2026) | Read-only reference for his comments ("Fig 6", "Eqs 6–7") |
| `docs/report.typ`, `docs/report.bib` | The deliverable | The text being written |
| `docs/project.typ` | Technical reference: model, scores, variances, every experiment, repo map, symbol-to-code table | Source of truth for technical definitions; uses the *code* names |
| `docs/citation-audit.md` | Audit of every citation (Sept 2026); findings 2–6 applied | Check before touching citations |
| `docs/TYPST.md` | Typst build and syntax gotchas | Read before editing `.typ` files |
| `docs/sync-setup.md` | How raw data (parquet) syncs between machines | Only if data seems missing |
| `README.md` | Setup, regenerating data, repository layout | |

## What to read for each kind of task

Always: this brief, then "Where things stand" and "Decisions" in [[Finalization plan]].

- **Writing or outlining:** [[Results selection]] §1–2 → the step and section of [[Finalization plan]] you are working on → [[Michael]] (comments 2–7) → `Outline.md` if it exists → the relevant part of `docs/report.typ`.
- **Analysis or figures:** [[Results selection]] §2–4 → the matching section of `docs/project.typ` → `experiments/report_figures.py` and `notebooks/analysis.ipynb` → outputs in `results/report/{figures,tables}`, `results/switching/figures`, `results/full_sweep_v2/`.
- **Literature or citations:** `docs/citation-audit.md` → `docs/report.bib` → the "Citations" block in [[Finalization plan]] Step 3b.
- **Building the PDF:** `docs/TYPST.md`. Build with `typst compile --root . docs/report.typ build/typst/report.pdf`.

## Working rules

1. **No invented numbers.** Every number in the text comes from a table, CSV or notebook output. Say which one when you report it. If a number cannot be traced, mark it `(CHECK)`.
2. **No invented citations.** Only cite works you have verified exist and say what you claim. Otherwise write `(TO CITE)` with a note.
3. **Framing rules** (see [[Results selection]] §1):
   - State results as facts about a listener, not about a test statistic.
   - The cost of vigilance is an assumption with citations, never a result.
   - The always-vigilant listener is a benchmark with extra information, not a competitor.
   - The model is "Fang et al.'s model in different notation", not a list of deviations.
4. **Simple main text.** Every main-text figure answers an RQ; everything else goes to the appendix (Michael 4b, 6).
5. **Writing style:** plain, short sentences for a cognitive-science reader. Intuition before equations. No hype.
6. **No new simulations** without asking first: they are Track B, not the report.
7. **Do not contact anyone.** Do not push or share without being asked.
8. **Keep the documents current.** When you finish a task, tick its box in [[Finalization plan]], update "Where things stand", and add any decision to "Decisions" with the date. New numbers or a chosen plot go into [[Results selection]]. Don't create new planning documents when an existing one has the right section.
9. Raw data (parquet) is not in git. If it is missing, see `docs/sync-setup.md` or the README's regeneration table, and ask before running long jobs.
