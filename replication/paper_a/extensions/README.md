# Extended Paper A replication

Run commands from the extracted archive root. The tested environment was Python 3.10.20 on Windows with the pinned packages. Use a fresh environment, keep Python assertions enabled, and retain the directory structure.

    python -m pip install -r paper_a/extensions/requirements.txt
    python paper_a/extensions/rebuild_extended.py

This CPU-only command rebuilds the extensions using the supplied aggregate files. It checks the solutions, reruns the schedule and error experiments, and regenerates four LaTeX tables and one figure. To regenerate the original paper's calculations as well, append --base. To also reconstruct the original panels from the two public archives, use --raw instead. The latter may download the datasets if absent. File names, URLs, digests and the optional kinase comparison are described in paper_a/README.md and panels.py. The named kinase comparison uses the supplied summary. Private records and raw archives are excluded.

The source package for the manuscript is separate. The --base and --raw options place all eight generated LaTeX tables and three figures in paper/ieee_composition_extended. Copy them into the source package before typesetting. The package_extended.py utility is for maintainers who have both the article and study in the project tree.

## Checking a decision

    python paper_a/extensions/lookup.py 7 0
    python paper_a/extensions/lookup.py 7 0 --free-shape
    python paper_a/extensions/lookup.py 7 0 --loss item --percent 10

The arguments count groups by observed contribution. Here seven groups contributed one positive and none contributed two or more. The default is the monotone policy with quota 15, cap 2 and deadline 3/4. The returned fraction is the probability of a single rejection decision at that deadline. Repeated use across looks has no certificate. The result is neither a posterior probability of infeasibility nor evidence of molecular activity.

## Reading the output in runs/paper_a/extensions

- optimal.py builds 30 clean-label programs. optima.csv reports the games. certificates.json stores exact policy and dual fractions. certify.py independently reconstructs constraints and checks feasibility and equality of the primal and dual values. verified.csv records these checks. Numerical basis choices may vary across solver versions.
- census.py derives census.csv and verifies small symmetric repair families by enumeration. The tight bound targets a single prespecified reference.
- schedules.py writes grids.csv, schedules.csv, schedule_panels.csv and integrated.csv. Replay uses 256 common draws per panel. The integrated results average over the exact distribution of observed positive-group counts and the decision coin.
- errors.py verifies six robust programs and writes robust_certificates.json, error_bounds.csv and errors.csv. Replay uses 512 common draws per panel in nine scenarios. Loss bounds assume independent persistent loss at the stated unit. Missingness marked as unknown is treated separately. Empirical averages and worst feasible risks have different denominators.
- tests.py checks special cases, terminal thinning, censuses, perturbations and lookup. exhibits.py produces the manuscript tables and plot. The analysis plan in the parent folder predates the extensions. These additional comparisons are retrospective.

CSV rates are fractions unless a parameter explicitly uses percentages. The article reports percentages. The supplied SHA256SUMS.txt describes the files before regeneration.
