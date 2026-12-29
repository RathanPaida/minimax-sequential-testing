# Paper A frontier replication

Start from the root of the extracted replication ZIP. Python 3.10.20 on Windows and the pinned dependencies were used. Preserve the directory hierarchy and leave Python assertions enabled.

    python -m pip install -r paper_a/extensions/requirements.txt
    python paper_a/frontiers/rebuild.py --quick
    python paper_a/frontiers/rebuild.py

The quick command reproduces the external test from the released group totals and the structural bounds. It rebuilds exhibits using the included frontier and timing estimates and verifies selected fits independently. The full command additionally optimizes the 36 information-class and schedule combinations, the delay games and the transfer study. It runs on CPU and may take several minutes. Append --raw to rebuild the external group summaries using the named public releases and the Tox21/ToxCast files. This may download archives. The earlier study and its instructions remain in the parent, extensions and sequential directories. The source package is separate. Copy the regenerated figures and table fragments from paper/ieee_frontier into the article directory for typesetting.

## Public test

The archive includes the retrospective evaluation plan and frozen policies. Public repository details are withheld for review. The plan covers only the original three external sources.

MUV, ClinTox and SIDER were accessed after publishing the plan. The external analysis is retrospective. The separate sequential/PROSPECTIVE.md draft and cost ledger concern future independent measurements and have no status as a registered trial. No charge data were observed.

## Files under runs/paper_a/frontiers

- curves contains support points on each schedule. menu.csv summarizes the 18 grids. hulls.csv lists comparable costs and the interpolated differences. The all row family permits mixtures of the individually calibrated schedules. This finite menu does not represent every possible inspection time. Costs are expected labels with no early acceptance.
- grid.py constructs the shared risk and observation matrices. scalar.py prices full scalar histories using a tree recursion. verify.py compares three grids against direct optimization and reconstructs the published binary-tree mixture.
- extended_bounds.json contains rational feasible programs and dual multipliers from more_delay.py. extended_delay.csv includes 180 brackets across 90 comparisons, including repeated settings. bounds.csv gives the two binomial power curves and their normalized asymptotics. Its last two columns are fixed-cap limits.
- transfer.csv gives the original out-of-fold results and retrospective standardization. The latter reuses pooled risk and costs to choose mixture weights. These are distinct estimands. transfer_panels.csv records panel-level values. Costs equal 200 minus expected labels saved.
- sources_external.csv contains checksums, task counts and overlap counts. external_input.csv contains only group and item totals per panel. external_scores.csv and external.csv give the policy replay and conditional summaries. Empty denominators are blank. Rates are fractions. The manuscript uses percentages and differences in percentage points.
- LITERATURE.md maps the stopping theorem to prior work. See also the public plan and the manuscript discussion for limits on the empirical conclusions.

The ZIP checksum listing covers the files as distributed. No raw assay archive, private individual record, password or account token is required for the default replication.
