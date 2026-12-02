# Results selection

[[Finalization plan]] · [[Michael]] · [[AI brief]]

Written 2 December 2026 after going through every figure and table the simulations have produced: `results/report/` (42), `results/switching/figures/` (41), `results/full_sweep_v2/` (40 + analyses), and the earlier `group1`, `sus_variants` and `detection_comparison` sets, which are superseded and not considered further. Revised the same day after Kerem's comments (motivation, RQ structure, priorities of the new results).

**Naming used here:** surp1 = one-step predictive surprisal (code `surp2`); surp2 = posterior-averaged conditional surprisal (code `sus_1`). `project.typ` uses the code names.

Guiding rules, from Michael's 4b and 6: every main-text figure answers an RQ, simpler is better, everything else goes to the appendix. For a computational cognitive science reader, every result should be stated as something about a *listener*, not about a test statistic.

---

## 1. The story

**Motivation.** Fang et al.'s vigilant listener interprets every utterance with the possibility of persuasion in mind. That presupposes the listener already knows persuasion is in play. In ordinary conversation the listener usually does not know the speaker's intent or the context that would make persuasion likely. This is the main reason, and the original one, for modelling a listener who is not vigilant from the start. A second reason is that strategic interpretation of every utterance is plausibly costly. We state this as an assumption (with citations), not as a result, because we do not measure cost. So the question is: **how can a listener who interprets by default as if the speaker were cooperative come to suspect persuasion at all?**

Under this framing the always-vigilant listener is a benchmark that has information the switching listener lacks (it knows persuasion is possible). It is not a competitor that the switching listener has to beat on accuracy.

> A listener who trusts by default can become suspicious from word choice alone. It notices that the speaker keeps choosing descriptions that a cooperative speaker who saw the same evidence would not have chosen.
> **(RQ1: the detection mechanisms)** Two ways of measuring "unexpected" give very different detection rates. Measured against what the speaker plausibly saw (surp2), persuasion is detected reliably. Measured against what is said in general (surp1), the listener's beliefs drift towards the persuader and the persuasion stops looking surprising. The two measures differ exactly by the surprise that belief revision can explain away.
> **(RQ2: what makes a speaker detectable)** Sharper, more strategic persuaders are caught quickly. Sloppy, near-literal persuaders are hard to tell apart from honest ones. The threshold c sets the trade-off between false alarms and power and is the natural place for individual differences in skepticism. What is detected is "not the cooperative speaker I assumed", so an honest speaker who reasons one level deeper is also flagged.
> **(RQ3: what detection buys the listener)** A listener that switches to vigilant interpretation after detection ends up about as accurate as one that was vigilant all along, without needing to know in advance that persuasion was possible, and it interprets vigilantly only for part of the interaction.

## 2. Current results: what to show, and how

### Main text, grouped by RQ (about 6–7 items for a CogSci-length main text, about 6–8 pages)

| # | RQ | Result | Current source | Present it as |
|---|---|---|---|---|
| 0 | all | **Overview figure** (Michael 5) | new (§4 e) | Left: schematic of the setting (speaker sees O, says u; the credulous listener scores u, accumulates suspicion, switches at the boundary). Right: mini-panels with the headline numbers for RQ1–RQ3. Goes at the end of the introduction, next to the RQs. |
| 1 | RQ1 | **Detection rate over rounds, surp1 vs surp2.** By round 150 at α = 3, c = 3.5: surp2 catches about 0.92 of persuaders, surp1 about 0.47; false alarms about 3% for both. | `S5_latency` (left panel), `S11_tau_histogram`, `t-rates` | One panel: fraction of runs switched by round t. Four lines: 2 scores × {honest, persuasive}. This is Michael's "detection rate after N rounds". α = 3, c = 3.5 fixed; split by θ* / direction vs averaged still to be chosen from candidate plots (open decision 1). |
| 2 | RQ1 | **Why the mechanisms differ: absorption and the decomposition.** surp1 = surp2-like conditional surprisal + Bayesian surprise (§4 c). Under persuasion the credulous belief drifts, persuasive utterances become expected, and surp1's running mean returns to 0 or below at θ* = 0.2, 0.3, 0.7, 0.8, while surp2 stays positive at every θ*. | `S18_runmean_pers_up`, `S8_surp1_absorption`, `t-theta`, new (§4 c) | The equation in the text. Figure with two columns, θ* = 0.2 (surp1 fails) and 0.5 (both work). Top: running mean of both scores with the boundary. Bottom: the credulous E[θ] against θ*. If (c) gets a plot, the Bayesian-surprise term can be a third row. Drop the 9-panel grids; the per-θ* power for surp1 (0.85, 0.14, 0.19, 0.50, 0.94, …) fits in one sentence. |
| 3 | RQ2 | **Speaker rationality α and threshold c.** Power rises steeply with α (surp2 at c = 3.5: 0.57 at α = 1, above 0.95 from α = 4), while false alarms stay flat in α. c trades false alarms against power. | `S4_rates_vs_alpha`, `S16`, `t-rates`, `S3_roc` | Left: power and false alarm against α for surp2, three c values (S4 right panel, simplified). Right: a reduced `t-rates` table (c ∈ {2, 3.5, 5}). The surp1 version goes to the appendix. |
| 4 | RQ2 | **Speaker level (level mismatch).** An honest S2 is flagged at high α: 0.46 at α = 3, 0.99 at α = 10 (c = 3.5), against at most 0.08 for an honest S1. Persuasive speakers are caught equally often at both levels. | `W3_level_mismatch`, `L1_fa_ladder`, `t-w-rates` | W3 as is: switch rate against α, S1 vs S2 speaker, honest vs persuasive. It is already simple. Needs the explanation in §3 first. Motivate the level-2 speaker before this (Michael 7). |
| 5 | RQ3 | **What detection buys: accuracy.** At α = 3 the time-averaged error under persuasion is 0.059 for the credulous listener, 0.035 for the vigilant one and 0.035 for the switching one. Under an honest speaker all three are within 0.002. | `W9_listener_accuracy`, `t-w-acc` | Two panels (honest, persuasive; S1 speaker): mean \|E[θ] − θ*\| against round for the three listeners. Persuade-down goes to the appendix (it mirrors persuade-up, see S14). |
| 6 | RQ3 | **What detection buys: time spent vigilant.** | new (§4 d) | Fraction of rounds in vigilant mode against accuracy, switching vs always-vigilant. Worded descriptively ("vigilant in X% of rounds"), not as a cost claim. Can be merged into #5 as a third panel. |

**Hard vs soft switch (RQ3).** One paragraph in the text: there are many conceivable ways to switch; this is not the focus and choosing among them needs empirical data; we take two extremes (re-evaluate the whole history vs keep the credulous θ marginal and continue vigilantly) that bracket the interpolations. Results go in one sentence plus an appendix figure (`W11` / `W4`), unless they turn out to differ enough to matter for #5.

### Appendix (keep, short captions)

- Null calibration: `S1_null_calibration`, `S9_*` (variance), `S13_false_alarm_vs_T` (repeated-testing inflation), `D2`/`D3` diagnostics.
- Full grids: `S17`, `S18` (9 θ*), `S6_rate_surfaces`, `S12_dprime`, `S15`, `S16`, `S10_tau_violins_*`, `t-theta`, full `t-rates`, surp1 version of #3.
- Goal symmetry: `S14_goal_symmetry` (justifies showing only persuade-up).
- Switching details: `W8_switch_rate_vs_t`, `W10`, `W11` / `W4` (hard vs soft switch), `W13` (speaker near the boundary; drop `W12`, which duplicates it).
- Stopping rules: `R2`, `R3`, `R6` from `project.typ` (Robbins / anytime-valid alternative), at most one paragraph.

### Worth one sentence each in the text (cognitively interesting, not tied to an RQ)

- **Pragmatic sophistication is exploitable** (`B3_L1_vs_L0`): under persuasion the pragmatic credulous L1 ends up *less* accurate than the literal L0 hearing the same utterances. Matches Fang's "speakers exploit pragmatic inference". Motivation section.
- **Misled and confident** (`B5_coverage`, `F21_coverage`): under persuasion the credulous listener's own ±2 sd interval misses θ* in 40–70% of runs, while it stays calibrated under an honest speaker. So the listener cannot notice persuasion from its own uncertainty, and a separate signal is needed. Motivation section, or a small inset in #2.
- **Damage before detection** (`G1_damage_vs_theta`): by the time of the alarm, a persuade-up speaker has already pushed the credulous estimate up by 0.1–0.4 at low θ*. Supports the hard switch (RQ3).
- **Vigilance is not always better** (`F18_vig_vs_cred_A`): at θ* = 0.3 and 0.7 the always-vigilant listener is slightly *worse* than the credulous one under some persuaders (RQ3).
- **Speaker evasion is weak** (`W13`): an omniscient S2 barely changes its choices near the boundary. One sentence, with the "8-utterance space" caveat (RQ2 or discussion).

### Drop or archive

`W1`, `W2`, `W5`, `W6`, `W7` and `W12` are older versions of figures that `W9`, `W3` and `W13` supersede; `S2_separation` is superseded by `S15`. The `switching/figures/F*` set (study B regret, heatmaps, Fvig/Fcred dyads) is project-notebook material. Keep it in `project.typ` and cite it only if needed.

### Presentation fixes across all figures

- Rename the score legends ("prior/posterior predictive" → the report's names). Michael did not understand them.
- Pick a fixed colour per score and per listener type, used everywhere.
- Default to two or three representative θ* panels instead of nine.
- State α = 3 (Fang's value) and c = 3.5 (about 3% false alarms by round 150 for both scores) once in the text. That answers "why c = 3.5 in Fig 6?".
- The 150-round horizon needs no defence against Fang's 5-round experiment: that length was an experimental constraint, not part of the model.

---

## 3. Resolve before #4 (level mismatch) goes in the main text

`F12_expected_score` says that an honest S2's utterances have *negative* expected score under the S1 null at round 1 with a uniform listener prior. `W7`, `L4` and `F10`, however, show the honest S2's running mean staying *positive* (about 0.1–0.2) and crossing the boundary. The explanation of *why* an honest S2 is flagged is therefore missing or inconsistent. It must come from the belief dynamics after round 1, or from which observations dominate at a given θ*. Since #4 is a headline RQ2 result, it needs a clean mechanism: the model-based drift at the converged belief (§4 b) or a corrected F12. This is the one place where (b) is needed rather than optional.

---

## 4. New results: extra plotting or derivation from existing data (no new simulations)

| | Result | Use | Priority | Effort |
|---|---|---|---|---|
| ~~a~~ | ~~Detection within Fang's 5 rounds~~ | Dropped. Fang's 5 rounds were an experimental constraint; the longer horizon here is fine. | — | — |
| c | **surp1 = conditional surprisal + Bayesian surprise.** Candidate identity for the exact posterior q = P(O\|u): −log P(u) = E_q[−log S_inf(u\|O)] + KL(P(O\|u) ‖ P(O)). Verify, then handle the centering terms. A per-round plot of the two terms under persuasion is optional. | RQ1 (#2), Michael 2. The analytical connection between the two mechanisms; also gives the cognitive reading (surp1 needs only a predictive over utterances; surp2 needs "what would a cooperative speaker who saw O have said?"). | **High** | ½–1 day |
| d | **Time spent vigilant.** Fraction of rounds in vigilant mode (1 − τ/T) against accuracy, switching vs always-vigilant. | RQ3 (#6). | Medium | ½ day |
| e | **Overview figure.** | #0, Michael 5. Placement open. | Medium (do last, once results are fixed) | 1 day |
| b | **Model-based drift** at the converged credulous belief, per θ*, for both scores and for honest S2 (drift identity E[ξ] = KL + entropy gap). | Exploratory: look at it before deciding whether it goes in. Could explain the surp1 θ*-pattern (#2) and the level mismatch (§3). | Low (except as needed for §3) | 1 day |

## 5. New results: additional experiments (new simulations)

**Not a priority for Nick's report.** Kept here for the publication track, ordered by value for a cognitive science paper relative to cost.

| | Experiment | Why | Effort |
|---|---|---|---|
| A | **Run the listeners on Fang Exp. 2's actual 5-round utterance sequences.** Plot suspicion against round per sequence and compare with participants' speaker-type judgments (Table 2; data and materials are public). | Michael: "relating the model to the data from Kay would be great". The cheapest real model–data link, including the *naturalistic* condition that the switching listener is meant to model. | 2–4 days, including getting the materials |
| B | **Fang-world robustness:** rerun the core sweep at m = 5 (published Fang et al.) instead of m = 7 (their earlier write-up, which the code reproduces). | Optional for publication; results are not expected to change much. | ½ day + compute |
| C | **Listener α ≠ speaker α.** The listener assumes α = 3; the speaker's true α varies; honest speaker only. | Michael 7 ("α known"). Predicts false alarms from over-rational honest speakers, the same phenomenon as the level mismatch. Without the run, speculate in the discussion. | ½ day + compute |
| D | **Inattentive listener:** credulous updating plus tracking the LLR of the *known* persuasive strategy; compare detection with surp2. | Michael's technical-route idea, but cognitively meaningful too: "surprise in general" vs "evidence for a known but ignored possibility". | 2–3 days |
| E | **Nested quantifiers** ("Q1 of the patients had Q2 of the sessions effective", n > 1). `rsa/environment.py` already implements nested truth conditions; the cost is observation-space size. | Michael: a cheap scope upgrade for either venue. Richer utterance space means more room for selective truth, and tests whether evasion stays weak. | 1–2 days + compute |
| F | **L0 grounding** instead of S0. | Michael 1 ("not important"). Robustness only. | 1 day |

**For Nick's report:** (c) first, then (d), (e), and (b) only as far as §3 needs it. No new simulations.

---

## Open decisions

1. **RQ1 headline numbers: aggregate or one setting?** Decided (2 Dec): fix α = 3 and c = 3.5; don't average over α or c. Averaging over θ* and persuasion direction is still open: it would hide whether detection depends on the persuader pushing with or against the true state. Next step: make the candidate plots (per θ*, per direction, aligned vs misaligned, averaged), then choose which go in the main text.
2. **Where does θ* go?** Open; decide together with 1 once the plots exist. It could be the explanation for surp1's failure (RQ1) or an alignment factor (RQ2).
3. **World size vs Fang (m = 7 vs 5).** Decided: keep m = 7 for the report. Kerem reproduced the m = 7 results of Fang's earlier write-up. Fang et al.'s published version uses 5; one sentence in the report says so, and results should not change much. Experiment B (m = 5 rerun) is optional, for publication.
4. **Placement of the overview figure.** Decided: end of the introduction, next to the RQs, as Fig 1.
