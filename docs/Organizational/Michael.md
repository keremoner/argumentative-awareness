# Michael — persuasion progress

[[Finalization plan]] · [[Results selection]] · [[AI brief]]

## Progress history

Dates were not supplied with this exchange. Entries follow the order of the emails and your latest update.

| Stage | What happened |
| --- | --- |
| Report sent | You sent the report and codebase. You identified incomplete citations and literature connections in sections 1–3 and missing analysis and discussion in sections 4–6. |
| Michael's review | He read the report, called the core proposal excellent, and said it contains potentially publishable work. His immediate advice concerns a clear and formally solid final report for Nick. |
| Current task | Prepare the final report, using his comments on motivation, research questions, figures, explanations, and literature support. |
| Possible later work | Consider publication direction and any additional modeling or empirical work separately. No venue or follow-up scope has been agreed here. |

The full emails follow, with headings and formatting added for readability. Links use their direct destinations. The paper and report linked in the emails have not been reviewed as part of organizing these notes.

## Kerem → Michael: current report

Dear Michael,

Thank you for your understanding, everything is going better recently and I am on track again. You can reach the current version of the report [here](https://github.com/keremoner/persuasion-detection/blob/main/docs/report.pdf) (also the codebase) that we can send to Nick after discussing and finalizing.

Sections 1-2) Citations are incomplete, and the claims relating the mechanism to the existing literature are not fully supported yet.

Section 3) Clear definition of the setting and the switching/suspicion mechanism. Again, claims relating the mechanism to the existing work is something I need to work on as there are parts already existing like the bayesian model criticism and sequential testing but I am not fully sure if they directly correspond to the mechanism I define. For the mathematical claims about the mechanism, there is some literature (martingale theory) that maybe useful to do more detailed mathematical analysis but I think it is good to keep it out of scope now.

Section 4-5-6) Results and plots from the simulations. It lacks analysis and discussion currently.

I recently read the published version of the Fang's opinion dynamics paper. The experimental results points to the direction that we were already working on, a truth-default listener who considers a non-cooperative intent only after a trigger, which I think make this project more relevant. The "naturalistic" listener setting where the listeners has not been informed at all about the speaker intent is, I believe, the perfect case which my switching listener is supposed to model. But since the vigilant listener model of Fang does not align with the experimental data in the setting where listener's are informed about the possible persuasive intent, it is worth to check the switching listener model in that setting as well.

Regarding the imprecise imitation dynamics paper, I will send my current work as soon as I can. After that I think we can discuss how we can plan out a short term project in the scope of relating EGT and information theory.

Best,

Kerem

## Michael → Kerem: review and next steps

Dear Kerem,

sorry for the very long time I took me to reply. There were several trips and conferences, and much just piled up.

I have now read through your write-up. The core proposal is excellent! I think that there is actually publishable content in here, irrespective of the project report (see below).

Below are some specific comments, mostly at a higher level, which I encourage you to take into account for the final report.

My main question to you right now is: what’s going to happen next? I guess that the first goal is to produce a report for Nick, and that this should be as formally solid as possible. But I also really think that there is publishable content here, and I would encourage you to consider finishing the report with that in the back of your head. My comments are geared towards a successful report, even though -admittedly- the points 3 and 5 below (marked with a *) are more important for a public-facing (publication) paper than for the internal report.

If you wanted to follow up on this, the main question to settle would be “which venue”: more cognitive vs more formal? In both cases, what you have may just be enough, but for each direction, a little bit extra could be the decisive factor.

For a more cognitive venue, i.e., Cognitive Science conference (deadline in early February), having an experiment with people would be awesome (but would likely require bringing someone else in (?)). Relating the model to the data from Kay (if feasible) would be great, too.

For a more technical / AI venue, it may be interesting to bring in a third possibility for detection, namely a listener who is in-between credulous and vigilant. Currently the credulous type doesn’t consider the persuasive speaker strategy at all, as if they could not even conceive of it. But we could also look at a model of a (strategically, resource-boundedly) inattentive listener. That one updates like a credulous listener, and is inattentive about the persuasive speaker, but they track (behind the awareness curtain) the surprisingness of the speaker’s actions by something like the log-likelihood ratio with respect to the persuasive speaker. The main conceptual difference is: tracking what’s surprising /in general/ vs. tracking what’s likely a sign for a known but ignored possibility.

For both venues, if the simulation code is factored so as to make that easy, going for the more encompassing scenario from Fausto’s paper (with utterances like “X of the students had Y of the questions {right|wrong}” could also be a relatively cheap upgrade in scope.

Let me know if you need more information.

I’ll also be in Amsterdam for visits to the ILLC in Nov / Dec and will participate in the Amsterdam Colloquium. If there’s a chance to say ‘hi’ in person, and that’s something you’d like to do, let’s do it!

Best

Michael

### 1. Grounding — not important

Kay (Ke) Fang used the S_0 setup, i.e., grounding literal meaning in truth-only production. In the work with Fausto ([paper](https://escholarship.org/uc/item/2bq1d71z)), we always used the literal listener L_0 to ground out the semantics. The latter is the usual RSA style. I asked repeatedly but never understood why Kay wanted to ground out in S_0. Kay’s approach means that the calculation of pers-str includes a (probabilistic) strengthening of ’some’ and ‘most’ to something more akin to ’some but not most/all’ or ‘most but not all’. That would actually only make the signal from pers-str weaker than that under an L_0 grounding. Just saying. We might actually just try the L_0 grounding as well, if the computational pipeline makes that easy enough.

### 2. Two surprisal calculations — medium important

What is the conceptual (or cognitive (e.g., cognitive effort)) difference between the two surprisal calculations? It seems to me that, perhaps, surp_2 may be more difficult, but I’m not sure how to to make that formal / precise. If you have an idea, that would strongly increase the ’take-home value’ and the big-picture motivation for this comparison (e.g., for a final report and a follow-up publication).

### 3. Motivation — *ultra important

Formulate a big-picture motivation and ’take-home message’ in informal terms, so that every reader understands what this is about in as general terms as possible. I.o.w., sell this research to your next-door neighbor. Write that out in the introduction / motivation, make it a red thread through the paper, and come back to it in the end.

### 4a. Research questions — ultra important

Formulate concrete research questions (ideally: in line with the big-picture motivation) for the investigations. Spell them out concretely, then structure the presentation of results along these RQs. The fewer RQs there are, the better. The sharper the RQs are, the better. The more a layperson understands an RQ, the better. To me, the main candidate for the leading RQ is something like “detection rate” after N rounds, i.e., the power from Tables 1 and 2 (if I understand it correctly). So, RQ1 could be which of the 2 surprisal notions yields better “detection rates”. Other RQs could then ask for additional factors that influence “detection rate” or interactions between surprisal notions and other factors (like c).

### 4b. Results and plots — very important

Results / plots should be addressed in order of the RQs. Each plot ideally clearly addresses at least one RQ. The goal of the main paper plots is NOT to show all variance, but to provide visual information that addresses a main conceptual point. The simpler the plot, the better (as long as it provides non-misleading information about the answer to the relevant RQ(s)). Any plot that does not directly address any RQ is prima facie appendix material.

### 5. Overview figure — *medium important

Can you streamline your findings into a single “Fig 1 take-home message” that comprises the RQs, the methods and the results?

### 6. Coverage — ultra important

Make sure that the key figures / plots clearly address all RQs.

### 7. Minor local issues

- treating α as known -> maybe at least speculate about what would change if α had to be inferred from the data jointly
- motivate the ‘higher-order iteration’ of a pragmatic speaker conceptually -> speakers could be attuned to detection … stuff like that; otherwise §5 comes a bit surprising
- first mention of formulation ‘centered scores’ came surprising to me; maybe elaborate / foreshadow a bit?
- passage between (6) and (7) was confusing (to me) at first, because of talking about expected values and variance for a discrete distribution P(u); (it IS clear as such, but just guide the reader a bit better)
- the hard vs soft switch -> maybe spend a bit more time justifying this; if I were you, I’d say stuff like: “not really the focus of this investigation; requires empirical data; but for this we need to see how detection works in the first place (the focus of this work); there are many conceivable possibilities; we take two extremes; there are many options that interpolate between them ….”
- I didn’t understand the use of “prior vs posterior predictive” in some of the plot legends
- The plots need to be better motivated and described in the text; also start with the plots that address your main RQs first (see main points above).
- Why did you focus on c=3.5 in Fig 6?

## Possible follow-up work

These are suggestions from the exchange, not an agreed work plan:

- Cognitive route: a human experiment, possibly with another collaborator, or a comparison with Kay Fang's data.
- Technical / AI route: an inattentive listener who updates like the credulous listener while tracking evidence for a known but ignored persuasive strategy.
- Broader utterance scenario from Fausto's paper: “X of the students had Y of the questions {right|wrong}”.
- Alternative L₀ grounding.
- A single overview figure for a publication.
- A possible in-person conversation during Michael's Amsterdam visits in November / December.

The early-February conference deadline is recorded as part of Michael's email, not as a verified current submission deadline.

## Later updates

Add future exchanges and decisions here, with dates when available.
