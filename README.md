# Gravity-related redundancy of variance–entropy wrist-acceleration descriptors

Code and participant-level results for an analysis of whether four wrist-acceleration descriptors (R, V, Vᵣ, H) and
four variance–entropy composites add information to conventional features for stress-related classification, with
gravity retained and separated, in four public Empatica E4 datasets (WESAD, PhysioNet stress/exercise, CATSA,
AffectiveROAD). All models are leave-one-subject-out logistic regressions with a deterministic fitting pipeline;
comparisons use paired participant-level ROC AUC.

## What is here

| Path | Contents |
|---|---|
| `code/` | Feature extraction (gravity retained, gravity-separated, posture), the deterministic LOSO pipeline, contrasts, external-dataset loaders, redundancy diagnostics, convergence and reproduction checks |
| `results/` | WESAD: per-participant scores, contrasts and run manifests for all six configurations (60/30-s windows × 0.1/0.3/1-Hz high-pass), summary tables, redundancy diagnostics |
| `external/<dataset>/results/` | The same for PhysioNet, CATSA and AffectiveROAD |
| `external/four_dataset/` | Four-dataset contrast and redundancy tables and the four-dataset summary figure |
| `external/convergence/`, `external/verification/`, `external/logs/` | Convergence re-fits, a fresh re-run of all 18 external analyses (identical results), console logs |
| `docs/environment.txt` | Software versions used for every result |
| `data/`, `external/<dataset>/data/` | Empty: window-level feature tables are created here from the raw recordings (below) |

**Not included:** raw recordings and window-level feature tables. WESAD is provided for academic, non-commercial use
and AffectiveROAD for research use; their derived window-level data are therefore not redistributed here. All feature
tables are regenerated deterministically from the raw recordings with the scripts below.

## Datasets

| Dataset | Participants | Source | Terms |
|---|---|---|---|
| WESAD | 15 | Schmidt et al. 2018, https://doi.org/10.1145/3242969.3242985 | Academic, non-commercial use |
| PhysioNet stress/exercise v1.0.1 | 36 | Hongn et al. 2025, https://doi.org/10.13026/he0v-tf17 | ODC-By 1.0 |
| CATSA | 50 | Motin et al. 2025, https://doi.org/10.17632/g7vbwsxzcy.1 | CC BY 4.0 |
| AffectiveROAD | 9 (13 drives) | El Haouij et al. 2018, https://doi.org/10.1145/3167132.3167395 | Research use |

## Reproducing

Python 3.13 and the versions in `requirements.txt` (`pip install -r requirements.txt`). Results were verified in that
environment only; other library versions and platforms were not tested.

```bash
# 1. WESAD feature tables and the six WESAD configurations
python code/wesad_gravity_removal.py --wesad-root <WESAD dir> --out data --features-only
python code/verify_reproduction.py --all                    # re-fits all six configurations, compares with results/
python -I code/analyze_features.py code/wesad_gravity_removal.py data/features_w60_fc0.3_baseline_vs_stress.csv rerun/gravity_w60_fc0.3
python -I code/make_tables_figure.py data results          # summary tables

# 2. External feature tables (move the outputs to external/<dataset>/data/)
python code/physionet_features.py code/wesad_gravity_removal.py <Wearable_Dataset dir> external/physionet/data
python code/catsa_features.py code/wesad_gravity_removal.py <CATSA dir> external/catsa/data
python code/affectiveroad_features.py code/wesad_gravity_removal.py <E4 dir> external/affectiveroad/data

# 3. One external configuration, and the check against the stored results
python -I code/analyze_features_tolerant.py code/wesad_gravity_removal.py external/physionet/data/pn_stress_w60_fc0.3.csv rerun/physionet/w60_fc0.3
python code/verify_external.py external rerun verification_summary.csv

# 4. Four-dataset tables and summary figure; redundancy diagnostics
python code/four_dataset_summary.py external/four_dataset/four_cfg.json out_four
python code/residual_null.py data/features_w60_fc0.3_baseline_vs_stress.csv out_red          # residual-information check
python code/variance_explained_original.py code/wesad_gravity_removal.py data/features_w60_fc0.3_baseline_vs_stress.csv out_ve_original.csv
python code/variance_explained.py code/wesad_gravity_removal.py out_ve.csv WESAD=data/features_w60_fc0.3_baseline_vs_stress.csv PhysioNet=external/physionet/data/pn_stress_w60_fc0.3.csv CATSA=external/catsa/data/catsa_w60_fc0.3.csv AffectiveROAD=external/affectiveroad/data/ar_w60_fc0.3.csv
```

Each script states its arguments in its first lines. `descriptor_value.py` and `shape_ratio.py` read the feature tables of the authors' earlier pipeline (column names such as `smoothness`, `micro_variance`); those
tables are available from the corresponding author on request.

## Licences

- Code (`code/`): MIT licence, see `LICENSE`.
- Results and documentation (`results/`, `external/`, `docs/`, this README): CC BY 4.0, see `LICENSE-results.md`.
- The datasets keep their own terms (table above); nothing here grants rights to them.

## Citation

Please cite this archive; `CITATION.cff` and the Zenodo record give its DOI. A related article has been submitted for publication.

## Contact

Georgios V. Taskasaplidis, University of Western Macedonia — gtaskasaplidis@uowm.gr
