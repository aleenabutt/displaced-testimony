# AI-use log


| Date | What | Tool | How I checked or changed it |
|---|---|---|---|
| 2026-11-12 | Project scaffolding: folder structure, `.gitignore`, `pyproject.toml`, README, docs templates, smoke test | Claude (via Desktop Commander) | |
| 2026-11-14 | Moved EHCVM files into data/raw/, deleted GPS file, generated checksum manifest, updated docs | Claude (via Desktop Commander) | |
| 2026-11-14 | Replaced CSV with Stata files in data/raw/, deleted GPS file, regenerated manifest, checked all files open (metadata only) | Claude (via Desktop Commander) | |
| 2026-11-17 | Listed variables of the four harmonised files (metadata only); PMT input mapping (docs/pmt_inputs.md); `schema.py`, `ingest.py`, `synthetic.py` and tests/test_ingest.py; ran ingest to write data/interim/households.parquet (aggregate summary only) | Claude (via Desktop Commander) | |
| 2026-11-19 | Documentary corpus: searched for candidate documents in the three §3.2 source types, proposed a shortlist (approved by me), downloaded 22 open-access files into corpus/1_technical_policy, 2_normative, 3_recipient_voice; checked each is the right document (title page only); wrote docs/corpus_log.md. No coding or analysis of document content | Claude (web search; downloads via Desktop Commander) | |
| 2026-11-19 | `pmt.py` and tests/test_pmt.py written and first tested on synthetic data in Claude's sandbox, then written into the repo via Desktop Commander; ran PMT on the household table (aggregate fit only) and diagnosed rank deficiency (aggregate null-space check) | Claude (sandbox, then Desktop Commander) | |
| 2026-11-19 | Installed JupyterLab in .venv; created notebooks/00_explore_pmt.ipynb (local, not tracked): PMT fit table, decile calibration, exclusion/inclusion error by coverage; checked headless that all cells run (outputs not displayed) | Claude (via Desktop Commander) | |
| 2026-11-26 | Looked up Aiken et al. (2022) Methods/Table 1 for benchmarks; wrote `evaluate.py`, `channels.py` and tests/test_evaluate_channels.py; ran ML calibration on the household table over 20 seeds (aggregate output only); computed comparable PMT metrics | Claude (web search + Desktop Commander) | |
| 2026-11-26 | Searched for Martinelli & Parker (2009) and Beegle et al. (2012) as anchors; checked library access via LibKey; wrote `selfreport.py`, `sweep.py` and tests/test_selfreport_sweep.py; ran sweep (aggregate output only); filled provisional decisions in simulation_settings.md | Claude (web search, LibKey, Desktop Commander) | |
| 2026-11-27 | Wrote `figures.py` and tests/test_figures.py; generated both figures; checked the scarcity figure's data for missing points (none) | Claude (via Desktop Commander) | |
| 2026-11-27 | Rewrote README; fixed checksum instructions and non-deterministic figure metadata; verified reproducibility and ran a fresh-clone test | Claude (via Desktop Commander) | |
| 2026-11-27 | Moved empty Untitled.ipynb into notebooks/; tested fresh clones on Python 3.11 (fails) and 3.12 (passes) and corrected the minimum version; added `--subset phone` sensitivity to sweep.py with a test; ran and compared it with the main results | Claude (via Desktop Commander) | |
| 2026-11-27 | Flattened ml_calibration.csv header in channels.py; reran channels (other tables unchanged) | Claude (via Desktop Commander) | |
| 2026-11-28 | Recorded supervisor approval in simulation_settings.md and decision_log.md; committed pmt_coefficients.csv | Claude (via Desktop Commander) | |
| 2026-11-28 | Wrote `mlpmt.py` and tests/test_mlpmt.py (incl. leakage test); added the boosted PMT as a fourth comparator in channels.py and sweep.py; updated tests for 3/4 comparators; reran pipeline and verified all existing rows unchanged; updated README | Claude (via Desktop Commander) | |
| 2026-12-02 | Wrote five supplementary figure functions and tests in `figures.py` / tests/test_figures.py; generated results/figures/fig_s1 to fig_s5 (PNG, PDF) from existing aggregate tables | Claude (cloud workspace; copied in via device bridge) | |
| 2026-12-04 | Suggested dissertation title wordings in response to supervisor feedback (Aleena confirmed this use is allowed); corrected README test count; packaged the artefact zip and checked tests from a clean extract | Claude (chat; Desktop Commander) | |
