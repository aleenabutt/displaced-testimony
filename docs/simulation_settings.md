# Simulation settings — to agree with supervisor

The proposal leaves these settings open. Fill in **Decision** and **Rationale** before the meeting, then record
the agreed values in `decision_log.md`. Settings marked ★ are the ones most likely to change the results.

| Setting | What's undecided | Options | Decision | Rationale |
|---|---|---|---|---|
| Corpus size | How many documents, and when to stop | Fixed number; stop at saturation (no new codes in 3–5 consecutive documents) | | |
| Misreporting range | What "rate" means | Share of applicants who misreport; size of understatement; both, swept separately | | |
| ★ Who misreports | Spread of misreporting | Uniform across households; concentrated just above the eligibility cutoff | | |
| Non-strategic noise | Size and shape of reporting noise | One level; three levels (low / medium / high), anchored to recall-error evidence | | |
| Budget | Share of the population covered | Match Aiken et al.'s national simulation (check the paper); plus 2–3 alternatives | | |
| Eligibility | Who counts as "in need" | Poverty line; bottom X% by consumption; match Aiken et al. | | |
| ★ ML calibration target | Which accuracy measure "published accuracy" means | Rank correlation; AUC; precision at the cutoff | | |
| Structured error | Overlap of ML error with the PMT's | Weight from 0 (random) to 1 (shared); two values or a sweep | | |
| ★ Break-even rule | Which outcome decides "outperforms" | Exclusion error at fixed budget; total error; welfare | | |
| Cost | What is costed | Drop from break-even; per-applicant costs (Afghanistan paper) | | |
| Repetitions | Runs per setting, seeds | Enough to report intervals | | |
