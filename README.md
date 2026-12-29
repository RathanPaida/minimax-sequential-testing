# Exact Minimax Sequential Testing for Quota Infeasibility in Grouped Finite Populations

[Article](paper/main.pdf) · [Supplement](paper/supplement.pdf) · [LaTeX sources](paper/) · [Validation guide](validation/README.md) · [Replication code](replication/)
 
Can a partially inspected panel still meet a quota when each group contributes only a limited number of positives? This project studies when a randomized inspection rule can safely stop for infeasibility. It derives finite optimization problems for deadline and sequential rules, checks their numerical certificates and evaluates them against retrospective assay panels.

The central trade-off is between early detection and the risk of stopping a feasible panel. Power can be close to the nominal false-stop rate when a panel is just below the quota. The manuscript separates worst-case guarantees from average performance on the replay datasets.

The **paper/** directory contains both articles, table inputs and figures. From there, run **tectonic main.tex** and **tectonic supplement.tex** separately. The **analysis/** directory contains the mathematical checks, policy analyses and prospective protocol draft. **validation/** contains benchmark results and independent verification scripts. **replication/** preserves the study code, fixed plans and aggregate inputs used by those analyses.

Before rebuilding anything, run **python verify_release.py** in the repository root to check the packaged files against [SHA256SUMS.txt](SHA256SUMS.txt). This uses only the standard library. Raw source archives are excluded from Git and are optional for aggregate verification.

## Quick verification

Use a working copy and install the packages in validation/requirements.txt. From the package root run

    python validation/verify_limit.py
    python analysis/check_guard.py
    python validation/verify_added.py

The first command checks all 162 deadline designs, including independent reconstruction of the finite kernels in 72 LP enclosures. The second command checks 64 scalar floors, feasible risk and conditional survival by rational arithmetic. The floor guarantee for the released rule allows a shortfall of 1e-10. The measured worst gap is approximately -9.062e-13. The last command independently checks the earlier 81 common-objective fits.

See validation/README.md for data definitions, exact inputs and the full rerun. It replaces generated outputs and requires a writable working copy. The historical externally evaluated rules are unchanged. This release uses existing retrospective datasets and adds no prospective observations.

## Reproducing the main comparisons

Run python validation/rebuild.py from the unpacked package root on a working copy using validation/requirements.txt. See validation/README.md for the full sequence. The 13-method simulation grid and the 81 common-objective cap fits address different questions. For the latter, the scalar anchor is refitted under the same average-power objective. The six-look assay policies are fixed separately. Use validation/decision.csv for whole-archive loss comparisons and validation/net_cost.csv for the order-specific economic analysis.

## Expanded validation

See validation/README.md for reproduction of the simulation benchmarks, disjoint external panels, paired bootstrap, screening schedules, cost replay and additional exhibits. These are retrospective and numerical extensions. The 3-look protected fit and the 6-look ToxCast floor are distinct policies.

## Findings and scope

* Proposition 1 gives the first-order constant for fixed caps and moving deadlines with q(1-p) diverging and p bounded below. It also gives near-census bounds and the exact criterion for power one. The exact intermediate limit for general caps is open.
* Theorem 6 covers nonlinear nonincreasing rewards. The rational envelope establishes a maximum between 0.154 and 0.159 percentage points on the two-look grid at quota 15 and cap two. The 0.110 figure applies only to the originally sampled rewards. The asymptotic argument is a mathematical proof for review, separate from the finite arithmetic certificates.
* The intact kinase assay table uses original assay groupings at three thresholds. The composition heat map shows which compositions are absent from the training data. The analysis was designed after the original study. The extra fit with a scalar detection floor uses ToxCast coefficients and all 64 scalar power constraints after the transfer failure was observed. It is exploratory and leaves the original policies unchanged.
* The prospective protocol is a draft. The retrospective external plan remains separate. No new registration, masked measurements, realized savings or clinical claims are made.

## Reproduction

Use Python 3.10.20 with assertions enabled. Run from the package root. The two standalone certificate checks use only the Python standard library.

    python analysis/check.py
    python analysis/check_guard.py
    python -m pip install -r replication/paper_a/extensions/requirements.txt
    python analysis/test_revision.py
    python analysis/replay.py
    python analysis/case_mix.py
    python analysis/paths.py
    python replication/paper_a/frontiers/verify.py

The tests include clearly artificial path and billing fixtures for software validation. Do not report these as observations. Replay produces assay_results.csv using the aggregate inputs, separately resampling documents and targets. The raw table uses largest for the maximum positive count on a single scaffold and pairs for ordered same-scaffold positive pairs. All probabilities in CSV files are fractions. The plate calculation uses 512 common tag draws per panel and integrates internal randomization. The path check compares analytic and direct simulation on every cap-only composition at threshold 8. The composition heat map is redrawn by case_mix.py. Original benchmark scripts, inputs and instructions are under replication/. Earlier manuscripts and the original two-look protocol are historical context only.

To refit the two new numerical analyses in a working copy, run

    python analysis/continuum.py replication
    python analysis/guard.py
    python analysis/check.py
    python analysis/check_guard.py

The continuum generator adaptively subdivides the reward interval until the upper and lower bounds differ by at most 0.005 points. The guard fit rationalizes the numerical solution and contracts it to meet every risk and survival constraint. Solver versions can change the chosen basis. The supplied certificates and policies are the reference outputs. The original fits in policies.json retain the digest in EXTERNAL_PLAN.md.

Optional raw regeneration uses python analysis/assays.py replication with data/raw/kinome_raw_union.parquet and runs/paper_a/{tox21,toxcast_data}.csv.gz under replication/ in the local research checkout. The parquet SHA-256 is 1f73691613ffa21d2c3f4dbdb18a03bdf8e1aa3a05d24fc5ba4edf02a91ae83d. The aggregate workflow requires no raw access. Assays are kept by assay, document and target, filtering observed exact records before collapsing canonical structures. The primary overlap exclusion removes 35 distinct matched structures among candidate records. Candidate panels require at least 20 structures, then at least 20 capped slots. Occurrence of an assay in a historical archive does not establish statistical independence.

## Prospective materials

Read analysis/PROSPECTIVE_V2.md before use. Analysis is offline after census lock. Supply one row per group using groups.csv and one row per panel per batch using cost_ledger.csv, including zero batches. Use tag endpoints 10, 12, 15, 17, 18, 19 and 20. measured_items counts unique requested panel items in each batch, excluding repeats. Leave unresolved group positives blank and log unresolved items. The ledger requires measured charges and plates, a common currency and invoice references for paid charges. Only after verifying independent batch billing, run

    python analysis/prospective.py locked_groups.csv locked_ledger.csv --independent-billing

The script reports complete-case results and missingness bounds. It cannot establish independence, masking, registration, roster completeness or validity of billing records. Protocol version 2 requires independent sign-off and a new registration before data access. The post hoc constrained rule is excluded from the planned primary pair.

## Review files

The public locator has been removed for anonymous review. Source files and data can still be matched against public materials by content. Review venue-specific anonymity, page limits, permissions and declarations before submission. The manifest covers this repository snapshot before rebuilding. Repository ownership and Git history can identify the author. For anonymous review, prepare a separate submission package.
