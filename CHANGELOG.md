# Changelog

## v1.1.1 (13 December 2026)
- Within-participant analyses now centre features within participant instead of z-scoring them before the pooled
  least-squares fit (coefficients common to all participants): `code/variance_explained.py`,
  `code/variance_explained_original.py` (log and untransformed branches) and `code/residual_null.py`. Z-scoring each
  participant separately forced participant-specific coefficients into one pooled fit and lowered R² artificially;
  for example, the gravity-separated R = mean|d_b| / (E_b + ε), an exact log-linear function of two gravity-separated
  conventional features, gave 0.86 instead of 1.00.
- Regenerated `external/four_dataset/variance_explained_within_participant.csv`,
  `results/redundancy/variance_explained_original_C5.csv` and `results/redundancy/residual_null.csv`. The residual
  analysis keeps its null result (all residual 95% intervals except R's include 0.5; Wilcoxon p 0.17-0.49).
  Raw-feature AUCs and all classification results are unchanged.
- Not changed: `code/descriptor_value.py` and `results/redundancy/descriptor_value_report.txt` are the archived
  independent check of the earlier analysis; its residual section still uses the earlier z-scored procedure and is
  superseded by `residual_null.py`.

## v1.1.0 (7 December 2026)
- First public release.
