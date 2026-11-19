# Corpus log

Documents for the documentary analysis (proposal §3.2). Files live in `corpus/<source-type>/` and are **not
tracked in git** (copyright). Sampling is purposive: documents are chosen to locate justifications for
excluding self-report, not to estimate their frequency. Paywalled items get a citation and DOI only.

Inclusion criteria (the three source types of proposal §3.2):

- **C1, technical/policy artefact**: describes or justifies a deployed ML or proxy-means targeting method.
- **C2, normative instrument**: humanitarian standard, the humanitarian principles, or an agency
  data-protection or accountability policy.
- **C3, recipient voice**: published perception-survey findings or interview study with recipients
  (published findings only; no respondent-level data).

Starting corpus fixed 2026-11-19 (22 files, 20 documents + 1 log-only entry).

## 1. Technical and policy artefacts (`corpus/1_technical_policy/`)

| ID | Citation | Criterion | URL (source of copy) | Retrieved | File | Notes |
|---|---|---|---|---|---|---|
| T1 | Aiken, E., Bellue, S., Karlan, D., Udry, C. and Blumenstock, J.E. (2022) 'Machine learning and phone data can improve targeting of humanitarian aid', *Nature*, 603(7903), pp. 864–870. doi:10.1038/s41586-022-04484-9 | C1 | https://www.nature.com/articles/s41586-022-04484-9.pdf | 2026-11-19 | T1_aiken_2022_ml_phone_targeting_togo_nature.pdf | Open access (CC BY). 30 pp incl. methods and extended data |
| T2 | Aiken, E.L., Bedoya, G., Blumenstock, J.E. and Coville, A. (2023) 'Program targeting with machine learning and mobile phone data: Evidence from an anti-poverty intervention in Afghanistan', *Journal of Development Economics*, 161, 103016. doi:10.1016/j.jdeveco.2022.103016 | C1 | https://par.nsf.gov/servlets/purl/10596470 | 2026-11-19 | T2_aiken_2023_program_targeting_afghanistan_jde.pdf | Publisher version (CC BY 4.0) via NSF Public Access Repository. Also available as World Bank PRWP 10252 |
| T3 | Grosh, M., Leite, P., Wai-Poi, M. and Tesliuc, E. (eds.) (2022) *Revisiting Targeting in Social Assistance: A New Look at Old Dilemmas*. Washington, DC: World Bank. doi:10.1596/978-1-4648-1814-1 | C1 | https://hdl.handle.net/10986/37228 | 2026-11-19 | T3_grosh_2022_revisiting_targeting_social_assistance_worldbank.pdf | CC BY 3.0 IGO. 578 pp; ch. 6 (PMT) and ch. 8 (machine learning) most relevant |
| T4 | Brown, C., Ravallion, M. and van de Walle, D. (2016) *A Poor Means Test? Econometric Targeting in Africa*. Policy Research Working Paper 7915. Washington, DC: World Bank | C1 | https://hdl.handle.net/10986/25814 | 2026-11-19 | T4_brown_2016_poor_means_test_wps7915.pdf | CC BY 3.0 IGO. Published version: *Journal of Development Economics* 134 (2018), pp. 109–124 (paywalled; citation only, DOI to add) |
| T5 | Human Rights Watch (2023) *"Automated Neglect": How The World Bank's Push to Allocate Cash Assistance Using Algorithms Threatens Rights*. New York: HRW | C1 (also C3) | https://www.hrw.org/report/2023/06/13/automated-neglect/how-world-banks-push-allocate-cash-assistance-using-algorithms | 2026-11-19 | T5_hrw_2023_automated_neglect_takaful.pdf | Free download, © HRW. Includes interviews with applicants and beneficiaries |
| T5a | — Annex I: Letters from Human Rights Watch | C1 | same page | 2026-11-19 | T5a_hrw_2023_automated_neglect_annex1.pdf | Part of T5 |
| T5b | — Annex II: Responses to Human Rights Watch | C1 | same page | 2026-11-19 | T5b_hrw_2023_automated_neglect_annex2.pdf | Part of T5. Responses to HRW's letters (first is UK FCDO, 16 May 2023); full list of respondents not checked |
| T6 | Coady, D., Grosh, M. and Hoddinott, J. (2004) *Targeting of Transfers in Developing Countries: Review of Lessons and Experience*. Washington, DC: World Bank | C1 | https://openknowledge.worldbank.org/entities/publication/ea5f3918-167a-5810-99a6-032b95c66686 | 2026-11-19 | T6_coady_2004_targeting_transfers_worldbank.pdf | Older reference text; allows 2004 vs 2022 comparison of PMT justifications |
| T7 | Aiken, E. et al. (2022) Replication code for 'Machine learning and phone data can improve targeting of humanitarian aid' [GitHub repository] | C1 | https://github.com/emilylaiken/togo-targeting-replication | — | *not downloaded* | Log only: no licence, so not copied (CLAUDE.md rule 5). URL matches the one already cited in docs/ |

## 2. Normative instruments (`corpus/2_normative/`)

| ID | Citation | Criterion | URL (source of copy) | Retrieved | File | Notes |
|---|---|---|---|---|---|---|
| N1 | CHS Alliance, Groupe URD and Sphere (2024) *Core Humanitarian Standard on Quality and Accountability*. 2024 edn | C2 | https://www.corehumanitarianstandard.org/languages | 2026-11-19 | N1_chs_2024_core_humanitarian_standard_en.pdf | Official English booklet; free, "© All rights reserved" (open standard) |
| N2a | United Nations General Assembly (1991) *Strengthening of the coordination of humanitarian emergency assistance of the United Nations*. A/RES/46/182, 19 December | C2 | https://documents.un.org/api/symbol/access?s=A/RES/46/182&l=en&t=pdf | 2026-11-19 | N2a_unga_1991_res_46_182.pdf | Scanned image, no text layer (OCR needed before coding). 4 pp, but the UN record lists 8 pp, so check the annex is complete |
| N2b | United Nations General Assembly (2004) *Strengthening of the coordination of emergency humanitarian assistance of the United Nations*. A/RES/58/114 (adopted 17 December 2003) | C2 | https://documents.un.org/api/symbol/access?s=A/RES/58/114&l=en&t=pdf | 2026-11-19 | N2b_unga_2003_res_58_114.pdf | Adds independence as fourth principle |
| N3 | OCHA (2022) *OCHA on Message: Humanitarian Principles*. New York: UN OCHA | C2 | https://www.unocha.org/publications/report/world/ocha-message-humanitarian-principles-enar | 2026-11-19 | N3_ocha_oom_humanitarian_principles.pdf | English version (the page also has Arabic). Earlier edition June 2012 |
| N4 | Inter-Agency Standing Committee (2017) *Commitments on Accountability to Affected People and Protection from Sexual Exploitation and Abuse*. Revised, November | C2 | https://reliefweb.int/report/world/2017-iasc-commitments-accountability-affected-people-and-protection-sexual-exploitation | 2026-11-19 | N4_iasc_2017_aap_psea_commitments.pdf | 1 p. Annexes 1–2 (guidance note, March 2018) on the same page, not downloaded |
| N5 | Inter-Agency Standing Committee (2022) *Statement by Principals of the Inter-Agency Standing Committee: Accountability to Affected People in Humanitarian Action*, 14 April | C2 | https://fscluster.org/ne_nigeria/node/20661 | 2026-11-19 | N5_iasc_2022_statement_aap.pdf | Copy hosted by Food Security Cluster (IASC link broken) |
| N6 | UNHCR (2022) *General Policy on Personal Data Protection and Privacy*, 20 December. Geneva: UNHCR | C2 | https://www.refworld.org/policy/strategy/unhcr/2022/124207 (copy via https://web.archive.org/web/2023id_/https://www.refworld.org/pdfid/63d3bdf94.pdf) | 2026-11-19 | N6_unhcr_2022_general_policy_data_protection.pdf | Refworld blocks direct download; Internet Archive copy of the Refworld PDF |
| N7 | World Food Programme (2016) *WFP Guide to Personal Data Protection and Privacy*. Rome: WFP | C2 | https://executiveboard.wfp.org/document_download/WFP-0000004049 | 2026-11-19 | N7_wfp_2016_guide_personal_data_protection.pdf | 129 pp |
| N8 | Marelli, M. (ed.) (2024) *Handbook on Data Protection in Humanitarian Action*. 3rd edn. Cambridge: Cambridge University Press / ICRC. doi:10.1017/9781009414630 | C2 | https://www.cambridge.org/core/books/handbook-on-data-protection-in-humanitarian-action/025CE3DFD1FAD908DD1412C20E49F955 | 2026-11-19 | N8_marelli_2024_icrc_handbook_data_protection_3ed.pdf | Open access, CC BY-NC-ND 4.0. Whole book (382 pp). Each page carries a Cambridge download stamp |

## 3. Recipient voice (`corpus/3_recipient_voice/`)

| ID | Citation | Criterion | URL (source of copy) | Retrieved | File | Notes |
|---|---|---|---|---|---|---|
| R1 | Kahn, Z., Pere, M.F.C., Aiken, E., Kohli, N. and Blumenstock, J.E. (2025) 'Expanding Perspectives on Data Privacy: Insights from Rural Togo', *Proceedings of the ACM on Human-Computer Interaction*, 9(2), pp. 1–29 | C3 | https://arxiv.org/abs/2409.17578 | 2026-11-19 | R1_kahn_2025_data_privacy_rural_togo_arxiv.pdf | arXiv preprint v1 (26 Sep 2024); cite the published version (DOI to add). Interviews in rural Togo after Novissi |
| R2 | Lummis, V., Desai, N., Lukhele, C. and Kahn, Z. (2025) *Improving the Transparency and Explainability of AI in the Targeting of Aid*. White paper. Berkeley: CEGA / GiveDirectly | C3 | https://cega.berkeley.edu/document/improving-the-transparency-and-explainability-of-ai-in-the-targeting-of-aid/ | 2026-11-19 | R2_lummis_2025_transparency_explainability_ai_targeting_cega.pdf | Recipient consultation, Kenya and Malawi. Year from upload path (Nov 2025); confirm |
| R3 | Ground Truth Solutions (2022) *Safety, dignity, and access must come first: Experiences of cash and voucher assistance in the Central African Republic*. Cash Barometer, March | C3 | https://alnap.org/help-library/resources/safety-dignity-and-access-must-come-first-experiences-of-cash-and-voucher-assistance-0/ | 2026-11-19 | R3_gts_2022_cash_barometer_car.pdf | Survey (n = 922) + 24 interviews; section on targeting and selection |
| R4 | Ground Truth Solutions (2021) *The key to fairness is inclusion: Communities call for greater involvement in aid*. Cash Barometer, Northeast Nigeria, June | C3 | https://calpnetwork.org/wp-content/uploads/2021/06/Cash_barometer_Nigeria_qualitative_report_final.pdf | 2026-11-19 | R4_gts_2021_cash_barometer_nigeria_qualitative.pdf | Qualitative follow-up to 2020 survey |
| R5 | Ground Truth Solutions (2022) *Rights, information, and predictability: Keys to navigate a complex crisis*. Cash Barometer, Somalia, December | C3 | https://static1.squarespace.com/static/62e895bdf6085938506cc492/t/63a56427e1353c78e883371e/1671783467200/GTS_Somalia_CashBarometer_December2022_EN.pdf | 2026-11-19 | R5_gts_2022_cash_barometer_somalia_dec.pdf | Chosen over the Feb 2022 bulletin and Jul 2023 qualitative report: §7 covers coverage vs fairness |

## Not included (and why)

- Aiken, E. (2024) PhD thesis, UC Berkeley: overlaps T1–T2.
- Survey studies of welfare-AI attitudes in the US/UK: not humanitarian or low-income targeting contexts.
- Blogs and press releases (e.g. CALP and GiveDirectly posts): secondary to the reports above.
