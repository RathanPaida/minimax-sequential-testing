# Additional retrospective validation, local analysis plan

Recorded before scoring these four endpoints with the three saved policies. This is an internal decision record, without trusted timestamp or preregistration. Earlier project work may have used these archives for other questions.

Use the complete local TDC Ames, hERG Karim, CYP2D6 Veith and CYP3A4 Veith binary tables. Each positive is Y=1 from that table. Use the original ToxCast six-look scalar and composition policies and the ToxCast fit with the per-composition scalar floor, unchanged. Require 20 slots, 15 hits and at most two per scaffold. Integrate early rejection and savings over the tag design. No early acceptance.

Use canonical RDKit structures without stereochemistry as the cross-file matching keys. Collapse duplicates per endpoint, dropping conflicting labels. Remove keys matching ToxCast, Tox21, MUV, ClinTox, SIDER or the ChEMBL kinase extract used in the reversal analysis. Allocate any remaining cross-endpoint matches to a single endpoint by a deterministic hash of the key, independent of label. Group by nonisomeric Murcko scaffold with distinct keys for empty frameworks. As sensitivity, also remove scaffolds present in Tox21 or ToxCast. Retain only aggregate group data in the distribution.

Partition each endpoint by permutation of sorted keys into full disjoint panels of 50 (primary), 30 and 100 (sensitivities), dropping tails. First partition seed 558901. For 1,000 alternative partitions use seeds 558902 through 559901. Report partition sensitivity using the 2.5 and 97.5 percentiles and count empty strata. These ranges describe the fixed archives and should not be interpreted as independent biological replication.

Report each endpoint separately. Primary contrast is floor-constrained minus scalar detection at H=10 through 14. Include unrestricted minus scalar, false stops at H>=15, cap-only failures and labels used. No pooling or choice of winner based on this replay. No retuning. No claim of biological generalization from four endpoints.
