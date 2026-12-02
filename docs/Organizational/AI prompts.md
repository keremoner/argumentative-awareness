# AI prompts

[[AI brief]] · [[Finalization plan]]

Prompts to paste into an AI session. Each one starts by pointing at [[AI brief]], which sends the assistant to the right documents. Step numbers refer to [[Finalization plan]].

## Generic start (any task)

> Read `docs/Organizational/AI brief.md` and follow its reading list for this kind of task before doing anything. Then: **<task>**. When done, update the Finalization plan (ticks, "Where things stand", dated decisions) as the brief describes.

## Step 1: CogSci survey

> Read `docs/Organizational/AI brief.md`, then Step 1 of `docs/Organizational/Finalization plan.md`. Find about 8 real papers matching the three groups listed there, and read each from its PDF. Record the items listed in Step 1 for each, then write the common skeleton and "what we take". Write the result to `docs/Organizational/CogSci structure.md`. Give a recommendation for open decisions 2 and 3. List any paper you could not access instead of summarizing it from memory.

## Step 2: Outline

> Read `docs/Organizational/AI brief.md`, `Results selection.md` §1–2, `Michael.md`, `CogSci structure.md`, and Step 2 of `Finalization plan.md`. Write `docs/Organizational/Outline.md`: per section, give its purpose, claims, figures/equations/citations, the Michael items covered, open items and page budget. Check it against the Step 2 requirements and show which item covers each requirement. Don't touch `report.typ` yet.

> (After the outline is approved.) Restructure `docs/report.typ` to the headings in `Outline.md`. Move existing text under the new headings and put cut text in a comment block at the end. Add one comment per section saying what goes there. Make sure it still builds.

## Step 3a: Analyses

> Read the AI brief, then `Results selection.md` §2, §4 and Step 3a of the Finalization plan. Do **<one item: RQ1 candidate plots / the decomposition (c) / the level-mismatch explanation / time spent vigilant (d) / figure presentation fixes>**. Use the existing data only. Report the numbers with their source, put the result into `Results selection.md`, and tick the box.

For (c) specifically, add: "Verify the identity algebraically first, then numerically on simulated rounds, before writing anything about it."

## Step 3b: Writing one section

> Read the AI brief, `Outline.md`, and the Step 3b checklist for section **<N: name>** in the Finalization plan. Write that section in `docs/report.typ` following the outline and the working rules. Take every number from a source you name, and use `(TO CITE)` where a citation is not verified. Then list what you left open.

## Citations

> Read the AI brief, `docs/citation-audit.md`, `docs/report.bib`, and the "Citations" block of Step 3b. Resolve the `(TO CITE)` markers in `docs/report.typ` <in section N / everywhere>. Verify each source exists and supports the sentence, and add DOIs. Report anything you could not verify instead of guessing.

## Review pass

> Read the AI brief, `Results selection.md` §1, `Michael.md` comments 3–7, and the Step 2 requirements. Build and read `docs/report.typ` as a CogSci reviewer would. Report where the red thread breaks, where an RQ is not answered, where a number does not match its source, and where a figure does not serve an RQ. Don't edit; list the issues by section.
