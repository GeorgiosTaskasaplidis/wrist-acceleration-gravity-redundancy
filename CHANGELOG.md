# Changelog

## v1.1.2 (24 December 2026): correction of the CATSA file reading
- **Error.** In three CATSA Baseline recordings (Sub30, Sub32, Sub50), the first two data rows of `ACC.csv` below the
  column names are the Empatica E4 header (session start in Unix time; sampling rate, 32.0) rather than acceleration
  samples. The other 197 recordings do not contain them. Up to v1.1.1, `code/catsa_features.py` read these rows as
  samples. This corrupted the first window of each of the three recordings (acceleration magnitude about 1e6 g) and,
  through the zero-phase high-pass filter, the body-acceleration features of the following window at 0.1 Hz.
  The same two rows are present in the BVP, EDA, HR and TEMP files of these recordings, which are not used here.
- **Fix.** `code/catsa_features.py` removes the two rows by a label-independent rule fixed before the results were
  seen (first row identical across columns and > 1e8, second row equal to 32). The three recordings now have 5,758
  samples and two (60 s) or five (30 s) complete windows; CATSA has 597 / 1,197 windows (60 s / 30 s) instead of
  600 / 1,200, with the same 50 participants and 450 / 900 positive windows. Every window of the other 197 recordings
  is numerically identical before and after the fix. No other code was changed.
- **Regenerated:** `external/catsa/results/` (all six configurations), `external/logs/catsa_log_*.txt`,
  `external/verification/log_catsa_*.txt`, and in `external/four_dataset/`:
  `four_dataset_contrasts.csv`, `four_dataset_redundancy.csv`, `k1_multiplicity_sensitivity.csv`,
  `variance_explained_within_participant.csv`, `Figure3_four_datasets.png/.pdf`. Removed:
  `external/convergence/catsa_w30_fc1*.csv` (the corrected CATSA runs produce no convergence warning).
- **Verification.** The six CATSA analyses were run twice in separate processes; per-participant results and
  contrasts are identical, so `external/verification/summary.csv` is unchanged (18 of 18 identical). The
  PhysioNet and AffectiveROAD rows are unchanged from v1.1.1, because their inputs and results did not change.
- **Effect.** Only CATSA rows change; all WESAD, PhysioNet and AffectiveROAD results are identical. The redundancy with
  gravity retained is unchanged (every Spearman correlation still at least 0.9996). After gravity separation, CG alone
  reaches AUC 0.714 in CATSA (previously 0.478, an artefact of the corrupted windows), so the descriptors P4b and CG now
  perform similarly there (P4b − CG −0.012 to +0.004) and adding P4b to CG (K5) changes AUC by −0.016 to +0.003
  (none significant after Holm adjustment; previously up to +0.208). K1 in CATSA: −0.013 [−0.038, 0.010] (previously
  −0.019 [−0.049, 0.009]). Variance explained (60 s, 0.3 Hz): C5 on P4o 95%–100% (previously 97%–100%); CG on P4b
  75%–100% (previously 65%–100%).
- Results of v1.1.1 remain available in that release.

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
