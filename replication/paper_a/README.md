# Paper A replication guide

The study evaluates decisions on fixed finite populations. It does not establish prospective clinical or laboratory performance. The local design lock in runs/paper_a/lock.json covers PLAN.md only. Keep its LF line endings. It is a local record, not an external timestamp. The composition policy was chosen after previous experiments on PCBA and kinase folds. Tox21 and ToxCast were reserved for this revision. Names and task identifiers are public. The grouped inputs contain no compound identifiers.

## Rebuild

Use a fresh extraction with Python 3.10.20 and paper_a/requirements.txt. Run commands from the extracted root. The scripts use one numerical thread and no GPU. Avoid Python -O, which disables assertions.

    python -m pip install -r paper_a/requirements.txt
    python paper_a/rebuild.py

This regenerates the exact certificates, 753-policy search, 256 paired schedules on each of 1,680 panels, bootstrap comparisons, figures and manuscript tables. The default consumes the shipped per-panel lists of [group size, observed positives] in runs/paper_a/panels.json. Generated figure PDFs and table TeX files go to paper/ieee_composition. The main LaTeX files and compiled article are supplied separately. Extract that archive there if rebuilding the manuscript. Binary figure metadata can vary across runs.

    python paper_a/rebuild.py --raw

This additionally retrieves two public archives if absent, verifies their SHA-256 digests and rebuilds the group lists. Put local copies in runs/paper_a to avoid downloading. The URLs are https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz and https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz. The expected file hashes are in panels.py. The named kinase comparison is optional and requires the exact local kinome_long_v3.parquet archive and digest in neighbors.py. Its reported results are included as neighbors.csv. Use python paper_a/neighbors.py if authorized access is available. No private archive is packaged.

## Interpretation

The primary comparison is C minus original near quota in Tox21. The larger ToxCast cohort and the maximin policy are additional evidence. Panel counts, exact probabilities, simulation estimates and bootstrap intervals have separate files. Rates in CSVs are proportions. The main article reports percentages. Confidence limits on differences are descriptive. The number of nonempty bootstrap replicates is explicit.

- sources.csv and available.csv give the filtering record and counts after exclusions.
- exact_panels.csv gives unclipped raw positives, singles s, doubles d, capped H, size capacity, group count n and exact policy probabilities. The name maximin denotes M. Infeasible panels have H below quota given enough slots.
- frontier.csv lists admissible policy pairs. Its uninspected measure is a fraction of the tag range. It is distinct from the labels saved in replay.csv. frontier.json includes a supplemental numerical game over individually admissible rules. The paper uses the direct rational proof.
- boundaries.csv records cumulative upper risks. G=0 denotes independent tags. Fixed positive G means an ordered sample without replacement. Negative cutoffs disable rejection. exact.csv records exact probabilities by composition.
- strata.csv and paired.csv summarize the primary estimand and sensitivity. operating.csv summarizes the simulation by source, method and design. The near_power column uses the interval q−5 through q−1 for each design. validation.csv contrasts simulated and exact overall early rejection.
- M-batched is exploratory. It uses the same rejection times, pooling the two early acceptance-only rounds. Plate counts assume one label per test well, 80 usable wells and no cross-round reuse. No monetary costs are assigned.

## Frozen single-partition decision interface

    python paper_a/decide.py schedule.csv --freeze members.csv --rule C
    python paper_a/decide.py schedule.csv --labels cumulative.csv --look 10

Supply one group column with one row per compound. Choose C, M or M-batched before outcomes. The generated plan fixes one tag, size and policy for each group. Keep it immutable under independent custody. Supply cumulative CSV columns group,measured,hits with exactly the groups due. Each measured count must match the frozen group size. Standard looks are 2, 5, 10, 15 and 20. M-batched uses only 10, 15 and 20. Earlier decisions are reconstructed from each cumulative file. Stop on the first decision. The software cannot establish the provenance of labels or prevent plan tampering. This tool supports only the specified single partition, quota 15, size 20 and cap two.
