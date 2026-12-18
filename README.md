# Activity-Based Demand from Trip-Based OD Matrices

Code for *Bridging Trip-Based OD Matrices and Activity-Based Travel Demand: A Survey-Informed
Optimization Framework* (Guo, Esekhaigbe, He, Bai).

The framework builds individual daily activity–travel plans that are consistent with the
origin–destination (OD) matrices of an existing trip-based model. It needs only a household
travel survey, American Community Survey (ACS) data, and the trip-based model's OD matrices.

1. **Synthetic population** – survey households are reweighted to ACS controls with Iterative
   Proportional Updating (IPU) and expanded to the target year (paper Section 2.1).
2. **Activity-chain expansion** – each synthetic person receives a survey activity chain, and
   chain lengths are resampled to match the 2017 NHTS (Section 2.2).
3. **Activity location assignment** – every WORK and OTHER activity is assigned a traffic
   analysis zone (TAZ) so that the reconstructed HW, HO, and NO trips match the target OD
   matrices. The constructive heuristic (Algorithm 1) and its local search are in
   `ala_heuristic.py` (Sections 2.3–2.4).

---

## Repository contents

| File | Purpose |
|---|---|
| `ala_heuristic.py` | Activity location assignment heuristic (Algorithm 1: Stage 1 work locations, Stage 2 other locations, Stage 3 local search). Command-line script. |
| `ALA_benchmark.ipynb` | Benchmarks of Sections 3.2–3.3: full ALA formulation and decomposition solved with Gurobi, the heuristic, and random sampling on small instances. Contains its own copy of the heuristic. |
| `ala_benchmark.py` | Script version of the benchmark notebook. |
| `TODO: population synthesis script` | IPU population synthesis (Section 2.1). |
| `TODO: chain expansion script` | Activity-chain assignment and NHTS resampling (Section 2.2). |
| `TODO: MATSim export script` | Optional conversion of the output to MATSim plans. |

---

## Data used for the KIPDA case study

| Data | Role | Access |
|---|---|---|
| 2001 KIPDA Regional Household Travel Survey | IPU seed households; source of activity chains | Open. Transportation Secure Data Center (NREL), https://doi.org/10.15483/1924735. Also archived at ICPSR (study 34720), https://doi.org/10.3886/ICPSR34720.v1 |
| American Community Survey 2019 5-year estimates | IPU control totals (income, household size, vehicles, housing type, age, sex, employment) for the five counties | Open. https://data.census.gov, or the API at https://api.census.gov/data/2019/acs/acs5 |
| 2017 National Household Travel Survey (NHTS) | Target distribution of activity-chain lengths by employment status, age group, and sex | Open. https://nhts.ornl.gov |
| KIPDA trip-based model OD matrices (HBW, HBO, NHB) | Targets for the location assignment | **Not open.** Provided by KIPDA for this study; request from the MPO. |
| KIPDA TAZ system (1,030 zones) and candidate-zone lists | Zone index and allowed zone pairs | TAZ shapefile from KIPDA. Candidate lists derived from the network distance threshold (see below). |

Study area: Clark and Floyd counties (Indiana) and Bullitt, Jefferson, and Oldham counties
(Kentucky).

---

## Input formats for the location assignment

All files are CSV. Zone IDs must be integers and identical across files.

### `zone_ids.csv`
One column listing every TAZ; this fixes the zone order.
```
zone_id
1
2
3
```

### OD matrices: `HBW_matrix_calibrated.csv`, `HBO_matrix_calibrated.csv`, `NHB_matrix_calibrated.csv`
Square matrices of daily person trips. The first column holds the origin zone ID, and the
header row holds destination zone IDs. Values may be fractional; they are rounded to integers
when read.
```
"","1","2","3", ...
"1",4.2,0.0,1.7, ...
"2",0.0,12.9,0.4, ...
"3",1.1,0.3,8.0, ...
```
- **HBW** – home-based work trips (HOME↔WORK).
- **HBO** – home-based other trips (HOME↔OTHER).
- **NHB** – non-home-based trips (OTHER↔OTHER, WORK↔OTHER, WORK→WORK).

### `candidate_zones.csv`
Allowed destination zones for trips from each zone, one row per allowed pair. This is the
distance constraint of the formulation (Eq. 9): a trip from zone `o` may only go to a zone
listed for `o`.
```
home_taz,candidate_zone
1,1
1,2
1,5
```
For KIPDA, zones have on average 915 candidates (range 95–1,010).
The KIPDA zone list and candidate file are included in `data/` (`zone_ids.csv`,
`candidate_zones.csv`); the OD matrices and the synthetic population are not.
TODO: state the distance threshold and the network used to build this file.

### Synthetic population (`.rds`, `.csv`, or `.pkl`)
One row per person with at least these columns:

| Column | Example |
|---|---|
| `person_id` | `1000231` |
| `home_TAZ` | `517` |
| `activity_chain` | `(01) Home-(07) School-(02) Office-(01) Another home` |

`activity_chain` lists the day's activities in order, each written as a two-digit code in
parentheses followed by its label. Only the codes are used:

| Code | Label | Treated as |
|---|---|---|
| 01 | Home / Another home | HOME |
| 02 | Office | WORK |
| 66 | Outside Sales | WORK |
| 03–10 | Store/Shop, Restaurant, Hospital/Doctor, Daycare, School, Recreation Place, Church/Religious, Other | OTHER |
| 00 | Stayed home / Other place | chain removed |
| 55 | Out of Area | chain removed |
| 77 | Trip starts or ends outside the area | chain removed |

Chains that neither start nor end at HOME are also removed before assignment.

---

## Running the heuristic

Requirements: Python 3.10 or later, with `numpy`, `pandas`, `numba`, and `pyreadr` (for `.rds` input).
```
pip install numpy pandas numba pyreadr
```

```
python ala_heuristic.py --pop synthetic_resampled.rds --dir path/to/inputs --out ala_out
```

| Option | Default | Meaning |
|---|---|---|
| `--pop` | required | Synthetic population file |
| `--dir` | `~/Downloads` | Folder with `zone_ids.csv`, `candidate_zones.csv`, and the three OD matrices |
| `--out` | `ala_out` | Output folder |
| `--seed` | 42 | Random seed |
| `--ls-passes` | 20 | Maximum number of local-search passes (Section 2.4.3) |

The full KIPDA run (1.07 million agents, 1,030 TAZs) takes about 3–4 minutes on one core.
The first run takes a few extra seconds while Numba compiles the code.

### Outputs (in `--out`)

| File | Content |
|---|---|
| `agent_assignment.csv` | One row per agent: `person_id`, `home_taz`, `activity_chain`, `type_sequence` (H/W/O), `taz_sequence` (TAZ of every activity, `-` separated), `flag_code`, `flag_reason`. Agents either receive a TAZ for every activity or are flagged with an empty sequence. |
| `trips.csv` | One row per reconstructed trip: `person_id`, `trip_num`, `origin_type`, `dest_type` (H/W/O), `origin_taz`, `dest_taz`, `trip_type` (HW, HO, NO). |
| `table6_matrix_level.csv` | Target and reconstructed totals, RMSE, and relative error for each trip type. |
| `table7_volume_bins.csv` | Mean error by target cell volume. |
| `matrices.npz` | Target and reconstructed matrices. |
| `run_log.txt` | Counts of flagged agents by reason, trips by type, local-search progress, and a consistency check that the matrices rebuilt from `trips.csv` equal the reconstructed matrices. |

Flag codes: `0` assigned; `1`–`4` no feasible work location in Stage 1 (conditions 1–3 of
Section 2.4.1, or no eligible zone); `7` no OTHER or WORK zone passes the remaining-demand and
look-ahead checks in Stage 2; `9` removed before assignment.

---

## Running the benchmarks (Sections 3.2–3.3)

Open `ALA_benchmark.ipynb`, set the paths in the *Settings* cell, and run the cells in order.
The exact formulations need **Gurobi with a full (e.g., academic) license**; the free pip
license is limited to 2,000 variables. Cell 0 of the notebook checks the license.

The benchmark instance is built from the same inputs: a random set of TAZs, a random sample of
agents living in them, and target matrices restricted to those TAZs (candidate pairs only) and
rescaled to the trips of the sampled agents. The paper's instance uses 8 TAZs, 200 agents and
seed 7. Exact solves use up to 24 threads and stop at a 1% relative optimality gap or after
1,800 s, as stated in Section 3.2.

Script version: `python ala_benchmark.py --pop synthetic_resampled.rds --dir path/to/inputs --task table5`
(or `--task figure3`).

---

## Applying the framework to another region

You need:

1. **A household travel survey** with person-level daily activity sequences (activity purpose
   in order) and household and person attributes matching the ACS controls. Map its activity
   purposes to the codes above, or edit `WORK_CODES` and `DROP_CODES` at the top of
   `ala_heuristic.py`.
2. **ACS tables** for the IPU controls in the study area (household income, household size,
   vehicles, housing type, age, sex, employment status), by county or a finer geography.
3. **NHTS data** (optional) to update chain lengths when the survey is old.
4. **The trip-based model's OD matrices** for home-based work, home-based other, and
   non-home-based trips, in the zone system used for the population's home zones.
5. **A candidate-zone list** for every zone, for example all zones within a network distance
   or travel-time threshold.

Then:

1. Generate the synthetic population with IPU and assign activity chains.
2. Export the population and the zone, candidate, and OD files in the formats above.
3. Run `ala_heuristic.py`, check `run_log.txt` and `table6_matrix_level.csv`, and use
   `agent_assignment.csv` / `trips.csv` downstream (for example, as input to an agent-based
   simulation).

Things to check for a new region:
- The trip purposes of the OD matrices must match the HW, HO, and NO definitions above
  (Table 2 of the paper).
- If the survey chains imply far more travel than the targets, many agents will be flagged as
  non-travelers; `run_log.txt` reports how many and why.
- Very small candidate lists can leave activities with no feasible zone.

---

## Citation

TODO: add the paper reference and DOI once available.

## License

TODO: choose a license (for example MIT or BSD-3-Clause).
