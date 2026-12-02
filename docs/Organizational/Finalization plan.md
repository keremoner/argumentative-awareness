# Finalization plan

[[Results selection]] · [[Michael]] · [[AI brief]] · [[AI prompts]]

Rewritten 2 December 2026, after [[Results selection]] settled the motivation, the RQs and which results to show. This document is the **order of work**. It says what is done in which step and when each step is finished. *What* the report argues and shows lives in [[Results selection]]. Where the two disagree, Results selection wins and this plan is updated.

## Where things stand

- `docs/report.typ` has not changed since 21 September. §1–3 (introduction, setting, mechanism) are drafted, but citations are still `(TO CITE)` and the framing predates the new motivation. §4–5 have figures without analysis, and §6 (discussion) is empty. 19 pages.
- The story, the RQs, the main-text figure set and the appendix set are decided ([[Results selection]] §1–2).
- Still to do on the analysis side: the candidate RQ1 plots, the surp1/surp2 decomposition (c), the time spent vigilant (d), the level-mismatch explanation ([[Results selection]] §3), the figure presentation fixes, and the overview figure (e).
- Nothing has been written to the new structure yet. **Next step: Step 1 (CogSci survey).** The analyses in Step 3a can run alongside it.

## Decisions

Dated. Add new ones at the bottom of the list, with the date.

- **Nick's report (2 Dec):** no strict format or length; 5–15 pages total is a good range. The main text should be about the length of a CogSci paper (roughly 6–8 pages; shorter is better). The detail goes to appendices, which can bring the total above 10. Main-text space is the binding constraint, so most figures go to the appendix and main-text figures are multi-panel reductions. The submission deadline is not recorded.
- **Structure (2 Dec):** the main text *is* a CogSci paper in structure, register and roughly in length, plus appendices for the derivations, diagnostics and extra figures. A 6-page CogSci submission (Track B) should then need only light trimming of the main text, not a rewrite.
- **Framing (2 Dec):** computational cognitive science. Motivation and RQs are stated about a listener, even though the results are simulations without human data.
- **Motivation (2 Dec):** how can a listener who interprets by default as if the speaker were cooperative come to suspect persuasion at all? Main reason: the listener usually does not know the speaker's intent or the persuasive context. Secondary reason: vigilant interpretation is plausibly costly. Cost is stated as an assumption with citations, never as a result. The always-vigilant listener is a benchmark with extra information, not a competitor.
- **RQs (2 Dec):** RQ1 = the detection mechanisms and how they compare. RQ2 = what makes a speaker detectable (α, c, speaker level). RQ3 = what detection buys the listener (accuracy, time spent vigilant; hard and soft switch as two extremes). Wording in Step 2 below; the full story is in [[Results selection]] §1.
- **Setting (2 Dec):** Fang et al.'s model, with only formulation and notation differing. The report says "same model, different notation" and gives a mapping, not a list of deviations. World size m = 7 (Fang's earlier write-up, which the code reproduces); the published version uses 5, and one sentence says so.
- **Persuasive utility (2 Dec):** report the code's form `E[θ|u]^α`, with one sentence that Fang et al. write `exp(α·E[θ|u])` and that both are monotone in E[θ|u]. No reruns. (Citation audit finding 1.)
- **RQ1 headline (2 Dec):** α = 3 and c = 3.5 are fixed. Averaging over θ* and persuasion direction is open (see Open decisions).
- **Overview figure (2 Dec):** Fig 1, at the end of the introduction, next to the RQs. Made last.
- **New results (2 Dec):** (c) the decomposition first, then (d), then (e); (b) the drift only as far as the level-mismatch explanation needs it. No new simulations for Nick's report; experiments A–F stay with Track B.
- **Contact (2 Dec):** Michael and Nick are not contacted until the report is final.

## Open decisions

1. **RQ1 aggregation and where θ* goes.** Per θ*, per direction, aligned vs misaligned, or averaged? Is θ* part of the RQ1 explanation (surp1 absorption) or an RQ2 factor (alignment)? Decide from the candidate plots (Step 3a).
2. **Related work: its own section or woven into the introduction?** Decide in Step 2 from what the surveyed papers do.
3. **Separate conclusion, or the end of the general discussion?** Same.
4. **Hard vs soft switch in the main text:** one sentence plus an appendix figure, unless the two differ enough to matter for #5 ([[Results selection]] §2).

---

## Step 1: Survey of CogSci papers → structure summary

**Goal:** know how papers like ours are built before deciding our outline.

**Which papers.** Aim for about 8. Every paper must be real and read from its PDF, not summarized from memory.

- *Closest in topic* (RSA, persuasion, deception, vigilance, trust): Fang et al. 2026 *Selective Truths* (CogSci; our base model), Barnett, Griffiths & Hawkins 2022, Oey & Vul (CogSci papers on lying and detecting lies), Carcassi et al. 2026 and Macuch Silva et al. 2024 if relevant, plus whatever recent CogSci proceedings turn up on epistemic vigilance or misleading-without-lying.
- *Closest in method:* CogSci papers whose contribution is a model and simulations *without new human data*, because that is our situation. These show how to motivate and present a simulation-only result to a cognitive audience.
- *One or two longer versions* (e.g. *Open Mind*, *Cognitive Science*, *Computational Brain & Behavior*), to see how detail is split between the main text and appendices or supplements.

**What to record per paper:**

- section titles and order, with an approximate length of each;
- the first paragraph: how the hook is made, and how fast it gets to the gap;
- where and how the RQs, aims or hypotheses are stated (explicit list vs prose);
- where the model is introduced, and how much formalism is in the main text vs the appendix;
- how simulation results are presented: one subsection per question? fixed parameter values stated how?
- Fig 1: what it is (schematic, overview, example) and where it sits;
- the number of figures and tables, and their complexity;
- the discussion: order of summary, interpretation, limitations, future work; whether there is a separate conclusion;
- abstract structure.

**Output:** `docs/Organizational/CogSci structure.md`. It has one short block per paper, then a synthesized *common skeleton* (section sequence, page share, where RQs and Fig 1 go), then "what we take", with any deliberate deviations and why.

**Done when:** about 8 papers are summarized, the skeleton is written, and open decisions 2 and 3 have a recommendation.

## Step 2: Outline

**Goal:** a section-by-section outline that follows the CogSci skeleton from Step 1 and covers everything Michael asked for.

**Inputs:** Step 1's skeleton; [[Results selection]] §1 (story) and §2 (main-text table); Michael's comments ([[Michael]]); the draft below.

**Requirements the outline must meet (from Michael):**

- [ ] The motivation is stated informally in the introduction, comes back at the end of each RQ's results ("so a listener can …"), and closes the paper (3*).
- [ ] Few, sharp RQs that a layperson understands; results are presented in RQ order (4a, 4b).
- [ ] Every main-text figure answers an RQ and is as simple as possible; every RQ has at least one figure (4b, 6).
- [ ] Fig 1 is an overview of the RQs, the method and the results (5*).
- [ ] Each minor issue (7) has a place: α known, motivating S2, foreshadowing centred scores, Eqs (6)–(7), hard vs soft, legends, c = 3.5.

**RQ wording (current; sharpen in the outline):**

- **RQ1:** Can a listener who starts out trusting detect a persuasive speaker from its word choices alone, and which notion of "unexpected" makes this possible?
- **RQ2:** What makes a speaker more or less detectable?
- **RQ3:** What does detection buy the listener?

**Draft outline** (a starting point, to be revised against Step 1; about 6–8 pages of main text, CogSci length; everything else goes to the appendices):

| § | Section | Pages | Contents | Main-text items |
|---|---|---|---|---|
| — | Abstract | — | Written last. Motivation → mechanism → one finding per RQ. | |
| 1 | Introduction | 1 | Hook: we trust by default, and a speaker can mislead without lying. Fang's credulous and vigilant listeners, and the gap: vigilance presupposes knowing persuasion is in play (truth default; cost as an assumption). Our proposal in one paragraph. RQ1–3. | Fig 1 (#0) |
| 2 | Model | 1.5–2 | 2.1 Setting: Fang's world, quantifiers, speakers and listeners, notation mapping, m = 7, utility sentence. 2.2 Detecting the unexpected: the two scores in words, then the equations; the decomposition (c) as the conceptual difference; centring and the suspicion score with threshold c. 2.3 The switching listener (hard and soft as two extremes). 2.4 A level-2 speaker, motivated as speakers attuned to detection. | decomposition equation |
| 3 | Simulations | 0.5 | Design and parameters (α = 3 and c = 3.5 with reasons, θ* grid, T = 150, number of runs); measures (detection rate, false alarms, accuracy, time vigilant). | |
| 4 | Results | 2.5–3 | 4.1 RQ1: #1 detection rate, #2 absorption and the decomposition. 4.2 RQ2: #3 α and c, #4 level mismatch. 4.3 RQ3: #5 accuracy, #6 time vigilant, the hard vs soft sentence. Each subsection ends with the answer to its RQ in plain words. | #1–#6 |
| 5 | General discussion | 1 | Answers per RQ, tied back to the motivation. surp2 as perspective-taking. The level mismatch as the defining property ("not the speaker I assumed"). Truth default and Fang Exp. 2. Limitations. Future work (A–F). | |
| 6 | Conclusion | 0.25 | The take-home message, once more (unless folded into §5). | |
| App. | Appendices | — | A: model details and full notation mapping. B: score derivations, variances, martingale property. C: null calibration and diagnostics. D: full grids. E: switching details. F: stopping rules. Contents as listed in [[Results selection]] §2. | |

For each section, the outline lists its purpose, the claims it makes, its figures, equations and citations, the Michael items it covers, and its open items.

**Output:** `docs/Organizational/Outline.md`, then the same structure as the headings of `docs/report.typ`, with one comment per section saying what goes there. The old text is moved under the new headings or cut, not deleted blindly.

**Done when:** every row of the main-text table in [[Results selection]] §2 has a place, every requirement above is ticked, and the main text is CogSci length (about 6–8 pages, shorter if possible).

## Step 3: Fill in the outline

### 3a. Analyses each section depends on

These can start now, alongside Steps 1–2. Each finished result goes back into [[Results selection]] (numbers, chosen plot), and its box here is ticked.

- [ ] **Candidate RQ1 plots** at α = 3, c = 3.5: per θ*, per persuasion direction, aligned vs misaligned, averaged. Settles open decision 1. → §4.1, #1.
- [ ] **(c) Decomposition.** Verify `−log P(u) = E_q[−log S_inf(u|O)] + KL(P(O|u) ‖ P(O))`, both algebraically and numerically on simulated rounds. Then work out what the centring terms add. Optional: a per-round plot of the two terms under persuasion. → §2.2, #2. *High priority.*
- [ ] **Level-mismatch explanation** ([[Results selection]] §3): resolve the F12 vs W7/L4/F10 inconsistency. Use the drift at the converged belief (b) if needed. → §4.2, #4. Needed before #4 can go in the main text.
- [ ] **(d) Time spent vigilant:** the fraction of rounds in vigilant mode against accuracy. → §4.3, #6.
- [ ] **Figure presentation fixes:** the report's score names in legends (`SC_LAB` in `experiments/report_figures.py`), one fixed colour per score and per listener, 2–3 representative θ* panels. Then regenerate the main-text figures.
- [ ] **(e) Overview figure (Fig 1):** last, once #1–#6 are fixed.

### 3b. Writing, section by section

**Order:** Model → Simulations → Results (each subsection as its analyses finish) → Discussion → Introduction → Abstract → Fig 1 → Appendices. The introduction is written after the results so that it promises exactly what is shown.

**1 Introduction**
- [ ] Plain-language motivation and take-home. Starting draft:
  > We usually trust what people tell us, and that is mostly the right policy. But a speaker with an agenda can mislead without lying, just by choosing which true thing to say. A listener who knows the speaker might have an agenda can take that into account when interpreting. Usually, though, we don't know this: nobody tells us the speaker's intent, and reading every utterance as possibly strategic would be demanding. So how does a trusting listener ever start to suspect? We show that it can notice from the *form* of what is said, using only its own model of a cooperative speaker. It keeps track of how often the speaker says things that a cooperative speaker who saw the same facts would not have said. How "unexpected" is measured matters: one natural measure is fooled because the listener's beliefs adapt to the persuader, while the other is not. Once suspicious, the listener can reinterpret what it heard and ends up about as accurate as a listener who knew about persuasion all along. And what triggers suspicion is "this speaker is not the cooperative speaker I assumed", not persuasion as such, so unusually sophisticated honest speakers trigger it too.
- [ ] Cost sentence with 1–2 citations (Fang et al.'s discussion; truth-default theory, Levine 2014/2022; Sperber et al. 2010; possibly Gilbert 1991). It gives a reason to model the mechanism and is not something we show.
- [ ] Fix "recovers the true state" → "reduces bias" (Fang's own text: "does not eliminate bias entirely").
- [ ] RQs as finalized in Step 2, next to Fig 1.

**2 Model**
- [ ] Correspondence with Fang et al.: a short notation mapping (their n patients with one session each ↔ our observation O; utility notation; truth-default prior [.25, .50, .25]). The code reproduces their earlier write-up (m = 7); the published version uses 5. Mark the two constructions that are ours: the world type ω (if still used) and the switching listener.
- [ ] Persuasive utility sentence (see Decisions).
- [ ] Score naming: use the report names everywhere and never "prior/posterior predictive" or "predictive checks". Add a report-to-code mapping to the README.
- [ ] Introduce the scores in words first, then the decomposition (c) as their conceptual difference. Cognitive reading, in the same assumption register as the cost argument: surp1 needs only a predictive over utterances; surp2 needs "what would a cooperative speaker who saw O have said?", so it is the more perspective-taking computation.
- [ ] Foreshadow centred scores before using them; guide the reader between Eqs (6) and (7) (Michael 7).
- [ ] Martingale paragraph: under the null the scores are a martingale-difference sequence, so false alarms grow with the horizon. Short in the main text, details in Appendix B.
- [ ] Hard vs soft switch paragraph: not the focus; choosing needs empirical data; many interpolations are possible; we take two extremes (Michael 7).
- [ ] Motivate the level-2 speaker before its results: speakers may be attuned to detection (Michael 7).
- [ ] Check maths, definitions and notation throughout.

**3 Simulations**
- [ ] Parameters and why: α = 3 (Fang's value); c = 3.5 (about 3% false alarms by round 150 for both scores; answers "why c = 3.5?"); T = 150 (Fang's 5 rounds were an experimental constraint, not part of the model); θ* grid; number of runs.
- [ ] Define the measures once: detection rate (power), false-alarm rate, accuracy |E[θ] − θ*|, time spent vigilant.

**4 Results** (figure set and numbers: [[Results selection]] §2)
- [ ] 4.1 RQ1: #1, #2. 4.2 RQ2: #3, #4. 4.3 RQ3: #5, #6, hard vs soft.
- [ ] Each figure: claim → what it shows → key number → caveat. Each subsection ends with the plain-language answer to its RQ.
- [ ] Place the one-sentence findings from [[Results selection]] §2 (pragmatic sophistication is exploitable; misled and confident; damage before detection; vigilance not always better; weak speaker evasion).

**5 General discussion**
- [ ] What each RQ showed, tied back to the motivation.
- [ ] Why surp2 works (the decomposition); the level mismatch as the defining property.
- [ ] Truth-default theory and Fang Exp. 2: the naturalistic condition is the case this listener models.
- [ ] α treated as known: speculate on joint inference (a wrong α is a wrong null, like the level mismatch) (Michael 7).
- [ ] Limitations: known α, small utterance space, no switching back, cost assumed and not measured, no human data.
- [ ] Future work: experiments A–F ([[Results selection]] §5), with A (Fang Exp. 2 sequences) and D (inattentive listener) first.

**Citations (cross-cutting)**
- [ ] Turn every `(TO CITE) /* @key */` into a real citation. Cite `sperber2010` at the first use of "vigilance". Drop or justify `wald1945`, `grice1975`, `itti2009` (keep the last if "Bayesian surprise" is used for (c)). Add DOIs.
- [ ] Read Seillier-Moiseiwitsch & Dawid (1993, JASA), a likely direct precedent for the standardized cumulative log-score test (surp1). If it matches, cite it as such and present surp2 as the extension to a latent observation. Box and Gelman stay as "draws on".
- [ ] Add citations found in Step 1 where they support a claim; Carcassi et al. 2026 and Macuch Silva et al. 2024 only if used.
- [ ] The status of earlier fixes is in `docs/citation-audit.md`. Findings 2–6 are applied, and finding 1 is handled by the utility sentence.

**Appendices**
- [ ] Move material according to [[Results selection]] §2 "Appendix", with short captions. Drop the superseded figures listed there.

## Step 4: Final pass and hand-off

- [ ] Check the red thread against the Step 2 requirements: does each RQ answer come back to the motivation?
- [ ] Consistency across abstract, introduction, RQs, results and discussion. Every number in the text matches its table or CSV.
- [ ] Captions, figure and table references, citations, the PDF build. Update the date and remove "Report for Michael Franke" in the header.
- [ ] Send to Michael → incorporate → send to Nick.

---

## Track B: publication (after the venue decision)

| Route | What's needed beyond the report | Notes |
|---|---|---|
| CogSci 2027 (cognitive), deadline early Feb (unverified) | Trim the main text to 6 pages; overview figure; ideally a model–data link to Fang Exp. 2 (experiment A; data and materials are public). A human experiment needs a collaborator and ethics approval, which is unrealistic by February. | Running the switching listener on the Exp. 2 sequences, including the naturalistic condition, is the cheapest "data" contribution. |
| Technical / AI venue | **Inattentive listener** (experiment D): updates credulously but tracks the LLR toward the *known* persuasive strategy; compare with surprise in general (surp1/surp2) | Closely related to the Bayesian-surprise decomposition (c). |
| Either | Nested quantifiers (E), listener α ≠ speaker α (C), L0 grounding (F), m = 5 rerun (B) | E is cheap in code (`rsa/environment.py` has nested truth conditions); the cost is compute. |

## Michael's comments → where they are handled

| # | Comment | Where |
|---|---|---|
| 1 | L0 grounding | Track B (experiment F) |
| 2 | surp1 vs surp2 difference | 3a (c); 3b §2 Model; §4.1 (#2) |
| 3* | Motivation / take-home | Step 2 requirements; 3b §1 Introduction; Step 4 red-thread check |
| 4a | RQs | Step 2 (RQ wording) |
| 4b | Results by RQ, simple plots | Step 2 outline; 3b §4 Results; 3a figure fixes |
| 5* | Overview figure | 3a (e); §1 Fig 1 |
| 6 | Coverage of RQs by figures | Step 2 requirements; [[Results selection]] §2 table |
| 7 | Minor issues | 3b §2 Model (centred scores, Eqs 6–7, S2, hard vs soft), §3 Simulations (c = 3.5), §5 Discussion (α known), 3a (legends) |
