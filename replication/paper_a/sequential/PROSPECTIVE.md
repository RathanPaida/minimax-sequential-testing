# Prospective paired evaluation of group composition

**Draft for public registration. No participants, new assays or costs are reported.** This protocol is for future use. It does not retroactively register any analysis in the article.

## Before registration

Record an independent data custodian, the source and dates of eligible panels, the responsible institution, the units of billing and currency, and the response and quality-control definitions. Specify exclusions, endpoint families, expected precision, a fixed number of independent panels justified by a blinded prevalence estimate, the false-stop penalty and the treatment of shared charges. Append a signed copy of the software and policy hashes. Publicly register the complete version and code before outcome access. Record the URL and timestamp. None of the archives used in the article are eligible.

## Decision and accounting

Use frozen 200-item panels, scaffold grouping, cap 2, quota 15 and list size 20. Exclude panels with fewer than 20 slots before inspecting outcomes and report their count. Select panels without response information and stratify using the distribution of group sizes only. Keep endpoints with shared groups together for uncertainty analysis. Generate independent uniform group tags once under the custodian's control and retain all seeds. Use the same order for both policies.

The two primary policies are the 185-label training fits in runs/paper_a/sequential/matched_policies.json, SHA-256 9480db7338140aebf02573512ee95624a16485bddaae6cdfc5f6d36e9a4a307c. Their expected costs are matched on the training archive only. At tags 10 and 15 out of 20 record the cumulative number of groups contributing one and at least two positives. No early acceptance. A separate masked process must complete every panel even after a simulated stop. A missing or invalid outcome blocks early abandonment until the batch is resolved. Retain failures and costs. A panel still unresolved at census has unknown feasibility. Report the number and best- and worst-case bounds for the primary contrast with these panels assigned to the stratum or excluded as appropriate.

For each complete path use policy.py to recover conditional rejection probabilities a and b. The probability of early rejection is a + (1-a)b. The probabilities of reaching the three batches are 1, 1-a and (1-a)(1-b). Preserve the complete observed invoice separately. Use cost_ledger.csv with one row per batch, counts and incremental service charges from actual records. For independent billing, weight each incremental cost by its reach probability and sum. Otherwise prespecify an invoice-level simulation retaining the true shared charges. Log source documents and any changes in price. Do not replace prices with assumed wells per plate.

## Analysis and release

The primary estimand is the mean paired difference in rejection probability, composition minus scalar, among panels with 10 to 14 selectable positives. Also report false stops among feasible panels, power among cap-only failures, the share of size and raw shortages, and paired differences in expected labels and projected expenditure over all panels. Compare against the 5% coin. Report projected costs separately from actual masked verification expenditure. Estimate 95% percentile intervals from 10,000 paired resamples of independent endpoint families using seed 340027. Record empty strata and any missing outcomes. Report a positive detection gain only if the primary interval excludes zero on the positive side. A cost-saving claim also requires the upper bound on the cost difference to be below zero. Treat secondary outcomes as exploratory.

End enrollment at the registered sample size. Report deviations, inconclusive results and adverse cost comparisons. Archive the signed analysis, summary outputs and public registration link with a data availability statement.
