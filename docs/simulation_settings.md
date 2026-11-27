# Simulation settings — to agree with supervisor

The proposal leaves these settings open. Decisions below were implemented on 26 Nov 2026 and are
**provisional until agreed with the supervisor**; agreed values are recorded in `decision_log.md`.
Settings marked ★ are the ones most likely to change the results.

| Setting | What's undecided | Options | Decision | Rationale |
|---|---|---|---|---|
| Corpus size | How many documents, and when to stop | Fixed number; stop at saturation (no new codes in 3–5 consecutive documents) | *(documentary strand — see corpus_log.md)* | |
| Misreporting range | What "rate" means | Share of applicants who misreport; size of understatement; both, swept separately | Rate = share of households who misreport, swept 0–1 in steps of 0.05. Size fixed per run at two levels: **proportional** (understate by 25%) and **claim_poor** (report the consumption of a randomly drawn target-group household; never above own value) | Uniform understatement by everyone leaves the ranking, and so quota targeting, unchanged; only the share who misreport matters. claim_poor is the worst case for self-report |
| ★ Who misreports | Spread of misreporting | Uniform across households; concentrated just above the eligibility cutoff | Both reported. **Uniform** provisionally primary (matches the generic "self-reports are unverifiable" justification); **concentrated** (non-target households nearest the cutoff first) as the worst case | To confirm against RQ1 coding: which presumption the documents contain |
| ★ Non-strategic noise | Size and shape of reporting noise | One level; three levels (low / medium / high), anchored to recall-error evidence | Three levels of Gaussian log-scale noise: sd 0.10 / 0.25 / 0.50 | Order of magnitude anchored to Beegle et al. (2012): recall modules 16–19% below benchmark diary. Their errors are non-random and larger among poorer households; random noise is a simplification (Further Work) |
| Budget | Share of the population covered | Match Aiken et al.'s national simulation (check the paper); plus 2–3 alternatives | Poorest 29% (primary, household weights); 10/20/30% and poverty line (secondary, person weights) | Aiken et al. (2022) quota; secondary covers scarcity argument |
| Eligibility | Who counts as "in need" | Poverty line; bottom X% by consumption; match Aiken et al. | Poorest 29% by survey consumption (primary); below `zref` (secondary) | Matches Aiken et al. |
| ★ ML calibration target | Which accuracy measure "published accuracy" means | Rank correlation; AUC; precision at the cutoff | Weighted Spearman 0.45 (household weights); AUC and recall checked, not targeted | Aiken et al. (2022), Table 1, national scenario |
| Structured error | Overlap of ML error with the PMT's | Weight from 0 (random) to 1 (shared); two values or a sweep | Two values: 0 (ml_random) and 1 (ml_structured, built from out-of-fold PMT) | Proposal §3.3 two variants |
| ★ Break-even rule | Which outcome decides "outperforms" | Exclusion error at fixed budget; total error; welfare | Lowest misreporting share at which self-report's mean exclusion error reaches the comparator's (PMT, each ML variant), linearly interpolated; per spec | Matches RQ3 and proposal §3.3 step 4. Under a quota with equal shares, exclusion ≈ inclusion error |
| Cost | What is costed | Drop from break-even; per-applicant costs (Afghanistan paper) | Dropped as a computed outcome; discussed in prose | Under a fixed budget with equal transfers, transfer cost is identical across channels; administrative cost differences argued from sources |
| Repetitions | Runs per setting, seeds | Enough to report intervals | 20 seeds per setting; mean and sd reported | Seed spread ≈ ±1 point on exclusion error |
