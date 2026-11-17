# PMT inputs: what EHCVM provides

Mapping of the standard proxy means test input groups onto the clean household table
(`src/displaced_testimony/schema.py`), built from the harmonised EHCVM files. Raw variable names in brackets.

| PMT input group | Available (clean name ← raw) | Gap / note |
|---|---|---|
| Location | region ← `region`, urban/rural ← `milieu`, agro-ecological zone ← `zae` | Prefecture (`sousregion`) exists in individu but not carried over |
| Household demographics | `hhsize`; counts aged 0–4, 5–14, 15–64, 65+ and `dependent_share` (from individu, residents) | — |
| Head characteristics | sex, age, literacy, education level, occupation category (`hgender`, `hage`, `halfab`, `heduc`, `hcsp`) | Head's branch/sector and activity status left out for now |
| Dwelling | tenure (`logem`); durable walls/roof/floor (`mur`, `toit`, `sol`); safe water dry season (`eauboi_ss`); grid access (`elec_ac`); improved toilet (`toilet`) | **Gap:** number of rooms (crowding), cooking fuel, dwelling type — only in section 11, not harmonised |
| Durable assets | TV, iron, fridge, stove, computer, decoder, car | **Gap:** fuller asset list (motorbike, bicycle, radio, furniture) only in section 12; motorbike is a common Togo PMT input |
| Communication / finance | any member with mobile phone (`telpor`), any member with bank or other account (`bank`) | Phone ownership only, no handset type or usage — Novissi's phone-metadata model cannot be reproduced from EHCVM (expected; the ML channel is calibrated, not trained on phone data) |
| Agriculture | land area (`superf`), large/small ruminants, pigs, poultry | Units of `superf` to confirm in the basic information document; missing set to 0 (see decision log) |
| Shocks | in ehcvm_menage but excluded | Not standard PMT inputs |

Not used as inputs (outcome side): `pcexp`, `dtot`, `dali`, `dnal`, `zref`, deflators.
