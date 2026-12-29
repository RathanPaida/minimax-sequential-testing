# Paper A sequential study

Start here for the revised paper. Use Python 3.10.20 and the pinned packages in a clean environment with Python assertions enabled. Run from the extracted replication directory.

    python -m pip install -r paper_a/extensions/requirements.txt
    python paper_a/sequential/rebuild_seq.py

This CPU-only command reads supplied panel summaries, fits the 24 delay programs and matched policies, computes transfer results and independently enumerates a small cost example. It checks all rational bounds, regenerates aggregate outputs under runs/paper_a/sequential and writes three tables under paper/ieee_sequential. The solvers for degenerate linear programs can choose different optimal policies across platforms. Use the distributed frozen policies for exact replay.

Use --base to also repeat the earlier calculations from public aggregate inputs. Use --raw to rebuild the public panels as well, which can download the two public archives. The earlier READMEs document the source filters. The optional --kinase flag requires the separately held source archive checked in panels_seq.py. Aggregate kinase.csv suffices for all policy comparisons and is supplied. Individual records and raw archives are excluded. The previous lock covered only the original deterministic comparison.

## Interpreting the files

- delay.csv has uniform risk, weighted value, upper bound, gap, excess over 0.05, and unweighted minimum detection for the returned policy. delay_certificates.json records rational decisions and dual multipliers. The variable order and complete constraints are reconstructed by delay.py. The composition first-stop array is conditional on the current state before conditioning on survival.
- matched.csv reports the matched numerical fits and Tox21 application. matched_policies.json stores both information classes at each cost. The solver uses a 1e-9 inward slack on path and risk constraints. Costs refer to mean inspected labels with no early acceptance. Holdout files contain prefix-specific transfers. The ceiling rows are the separate full-sample inequality sensitivity check. checks.csv summarizes these data. Strata without observations have blank rates.
- kinase.csv and kinase_scores.csv contain aggregate panel counts and rejection probabilities. cap.csv separates size, raw and cap failures. The blocked and shuffled panels reuse the same keys. Repeated thresholds are sensitivity analyses, never independent observations.
- coin.csv gives older power comparisons and their differences from 0.05, in proportions. New gains are stored directly with their corresponding analyses. Values in manuscript tables are percentages or percentage points.
- PROSPECTIVE.md and cost_ledger.csv are planning materials. No new assay costs were collected. To evaluate archived counts, use the following command for two singletons and one double at the first look, followed by five singletons and two doubles. It integrates the decision coins conditional on this path.

    python paper_a/sequential/policy.py 2 1 5 2

The separate article package includes both compiled documents and sources. The authoring tool package_seq.py requires both the article and analysis project folders. SHA256SUMS.txt records the distributed files before regeneration.
