# Peer-review notes: `claims_flow_model`

**Reviewer:** Kai James Azzopardi
**Date:** December 1st 2026
**Card reviewed:** `model_card.md`

## Manager perspective

The intended operational use is clear: a claims team lead uses a daily list of four open claims likely to breach the 35-day settlement SLA. The card reports useful operational evidence: the list exceeds the stated capacity on 45 of 181 test days, five alerts came after the deadline, and the median lead time is 7.4 days.

**Question / suggested improvement:** What should the claims lead do on an over-capacity day when more than four claims meet the alert threshold? Explain how the list is ordered, how the remaining claims are handled, and whether a human can override the ranking. The card identifies this as a limitation but does not yet explain the operating procedure.

## Regulator perspective

The card identifies the source dataset, its size, the excluded name and age fields, and the frozen test dates. It also states intended-use boundaries and human decision-making.

**Question / suggested improvement:** The “minimal risk” EU AI Act statement is categorical. Add a concise rationale and cite the supporting assessment, and state that this classification applies only to the described use. The tool prioritizes the timing of claims work, so explain how the team will check that the chase list does not systematically delay particular groups. Also include the dataset's license/version and a short note on how representative this dataset is of the claims the team would handle.

## Engineer-on-call perspective

The endpoint, settled-claim response, gate, PSI monitor and alias rollback command are useful operational details. The card distinguishes the registry champion from other candidate models.

**Questions / suggested improvements:**

- The MLflow run ID, Git commit and registry version are still placeholders. Fill them in before attaching this card to a registered version.
- State that the breach threshold of 0.43 was selected using validation data before the frozen test was scored. The card reports frozen-test precision, recall and F1 at that threshold, but does not say where the threshold was selected.
- Explain the stated MAE “noise floor” of 2.446 days: the reported model MAE is 2.440 days, slightly below it. If 2.446 is an estimated reference rather than a hard lower bound, label and explain it that way.
- PSI above 0.25 for two months currently triggers retraining by itself. Consider making PSI a review alert and requiring the matured-label F1 trigger (or another documented performance check) before retraining. Input drift alone does not establish that the model's predictions have degraded.
- Name the person or role who receives each alert and what they should do next. The card mentions matured labels after 60 days; show how that delay affects the monthly F1 review.

## Recommended highest-priority change

Clarify the retraining policy: **PSI above 0.25 for two months should trigger investigation; retraining should require evidence from matured outcomes, such as monthly F1 below 0.55, followed by chronological evaluation of a candidate.** This avoids retraining solely because inputs changed while making the model-quality trigger explicit.

Before attachment, also replace the MLflow run ID, commit and registry-version placeholders with the actual values. Those are factual completion fields rather than peer-review interpretation.
