# Temporal structure of task engagement reorganizes infra-slow BOLD dynamics

This repository accompanies the revised manuscript. Start in the folder containing `setup_paths.m`.

## Quick check without participant data

```matlab
setup_paths();
verify_release();
[effects, sites, power] = figure7_supplement(Section="s20",Plot=false);
```

[verify_release](funcs/verify_release.m) checks all 14 figure entries, the HZNU dependencies, and the [S20 workbook](Source%20Data%20by%20Figure/Supplementary%20Figure%2020.xlsx). It regenerates random sites, computes task-minus-Rest differences for random stimulation and checks all means and confidence intervals. It writes no files. To reproduce S20 from simulated time series, see the [network instructions](figure7/network/README.md#supplementary-figure-20).

## Finding the code

Each `figureN` directory has two public MATLAB files, `figureN_main.m` and `figureN_supplement.m`. Figure-specific analyses and plots live in `helpers`. Small bundled inputs live in `inputs`. The portable [Figure 7 network model](figure7/network) has its own workstation scripts. Use [setup_paths](setup_paths.m) to load the analysis paths. Avoid adding the entire tree recursively.

| Folder | Purpose |
| --- | --- |
| [config](config) | Dataset parameters, environment overrides and output locations |
| [preprocessing](preprocessing) | [Parcel PSC](preprocess.m) and [HZNU physiological regression](preprocessing/preprocess_hznu.m) |
| [funcs](funcs) | Shared analyses, resampling, surface loading and statistics |

### Published HZNU analyses

Each figure entry calls [preprocess_hznu](preprocessing/preprocess_hznu.m) as needed. Prepared cohorts are validated and reused. The first run from PSC and physiological recordings creates them. Raw CIFTI inputs require a separate preprocessing step.

| MATLAB call | HZNU results |
| --- | --- |
| `figure2_supplement()` | Run 1 pairs (24 participants), six-run spectra (20 participants), motion and physiology controls |
| `figure3_supplement()` | Duration-matched additive model and fractional power |
| `figure4_main()` | Canonical HRF estimates and maps |
| `figure4_supplement()` | Flexible HRF estimates and sinusoid control |
| `figure5_main()` | Six-run identification. Missing HRF estimates are fitted automatically. |
| `figure5_supplement()` | Paired classification and replication AUC |

Each entry also runs its other datasets. HZNU source tables are written automatically under `Results/HZNU_MATLAB/source_tables` by default. Separate S2, Welch and Spike choices appear in the supplementary index. Figure 5 identification includes a 10,000-permutation test by default.

## Running analyses

Use MATLAB with the toolboxes required by each analysis. The release checks were run in R2025a. Signal Processing Toolbox is used for spectral analyses, Statistics and Machine Learning Toolbox for model fitting and classification, Bioinformatics Toolbox for `mafdr`, and Parallel Computing Toolbox for parallel jobs. Some empirical analyses require SPM12, CIFTI-MATLAB, Connectome Workbench or gramm. The [Figure 1 supplement](figure1/figure1_supplement.m) is a placeholder. Supplementary Figure 1 belongs to Figure 2.

The synthetic illustration uses the included random draws and needs no participant data.

```matlab
setup_paths();
setenv('STEADY_UNSTEADY_DATA_ROOT',fullfile(tempdir,'steady_unsteady_demo'));
[spectra,fits] = figure1_main();
```

Before empirical analyses, switch to the study directory. Set the paths only for the tools and datasets you use. Tools already on the MATLAB path need no override.

```matlab
setup_paths();
setenv('STEADY_UNSTEADY_DATA_ROOT','/path/to/Steady-unsteady');
setenv('STEADY_UNSTEADY_SPM_ROOT','/path/to/spm12');
setenv('STEADY_UNSTEADY_REPLICATION_PSC_ROOT','/path/to/replication_roi_psc');
setenv('STEADY_UNSTEADY_HZNU_EVENTS','/path/to/HZNU_events.tsv');
figure2_main(Plot=false);
```

`Plot=false` skips graphics. An analysis can still fit models, perform permutations and write tables. To inspect code without running analyses, follow the links below or open the files in the MATLAB Editor. No entry point runs automatically.

## Main figures

| Figure | MATLAB entry | What to inspect |
| --- | --- | --- |
| 1 | [figure1_main](figure1/figure1_main.m) | Synthetic illustration in [Figure 1B](figure1/helpers/figure1_synthetic_psd.m). The other panels are schematic artwork. |
| 2 | [figure2_main](figure2/figure2_main.m) | UESTC [spectra](funcs/calculate_psd.m), [power-law fits](funcs/fit_linear_power_law.m) and [paired comparisons](figure2/helpers/psd_ple_peak_stats.m). |
| 3 | [figure3_main](figure3/figure3_main.m) | [Measured Rest plus fitted responses](figure3/helpers/uestc_additive.m), parcel differences and [paired effects](figure3/helpers/additive_statistics.m). This entry uses UESTC only. |
| 4 | [figure4_main](figure4/figure4_main.m) | HRF regression in [UESTC](figure4/helpers/figure4_uestc_residual.m) and [HZNU](funcs/hznu_hrf_residual.m), activation and beta–PSD maps. |
| 5 | [figure5_main](figure5/figure5_main.m) | [Classification](figure5/helpers/loso_svm.m), [reaction time](figure5/helpers/figure5_rt_statistics.m) and [cross-run identification](figure5/helpers/analyse_figure5_identification.m). See the separate tests below. |
| 6 | [figure6_main](figure6/figure6_main.m) | Single-node Jansen–Rit model, amplitude curves and local parameter sweeps. |
| 7 | [figure7_main](figure7/figure7_main.m) | Network spectra and gain sweeps from the [simulation archive](figure7/network/README.md). [Spatial agreement](figure7/helpers/figure7_spatial_agreement.m) uses fixed gains and all 47 participants. |

## Supplementary figures and table

| Item | Entry | Analysis |
| --- | --- | --- |
| S1 | [figure2_supplement](figure2/figure2_supplement.m) | Additional UESTC maps. |
| S2 | [figure2_supplement](figure2/figure2_supplement.m) | Use `Section="coherence"` for the [three-dataset analysis](figure2/helpers/figureS2_coherence.m) and [six-run HZNU estimates](figure2/helpers/figureS2_hznu_runs.m). |
| S3–4 | [figure2_supplement](figure2/figure2_supplement.m) | ZJU and HZNU replication, duration matching and frequency clusters. |
| S5 | [figure2_supplement](figure2/figure2_supplement.m) | [Motion and physiology controls](figure2/helpers/hznu_controls.m) with all eligible pairs per run. |
| S6–7 | [figure2_supplement](figure2/figure2_supplement.m) | Spectra without global signal regression (GSR). |
| S8–9 | [figure2_supplement(Method="Welch")](figure2/figure2_supplement.m) | Welch spectra in all three datasets. |
| S10–11 | [figure2_supplement(Method="Spike")](figure2/figure2_supplement.m) | Spike regression with [aligned FD and standardized DVARS](funcs/spike_confounds.m). |
| S12–13 | [figure3_supplement](figure3/figure3_supplement.m) | [HZNU duration-matched time-domain model](figure3/helpers/hznu_matched_additive.m), fractional power and [peak replacement](figure3/helpers/peak_replacement.m). |
| S14–15 | [figure4_supplement](figure4/figure4_supplement.m) | Flexible HRF and Unsteady task. The [sinusoid control](figure4/helpers/figure4_sinusoid.m) also runs independently. |
| S16–17 | [figure5_supplement](figure5/figure5_supplement.m) | UESTC confusion matrices and band comparisons, HZNU and ZJU classification. |
| S18 | [figure6_supplement](figure6/figure6_supplement.m) | Single-node reference spectra and low-frequency sweeps. |
| S19, S21 | [figure7_supplement](figure7/figure7_supplement.m) | Jittered input and reference coherence from the workstation archives. |
| S20 | [figure7_supplement(Section="s20")](figure7/figure7_supplement.m) | [Power in non-input parcels](figure7/helpers/figure7_s20.m) for empirical, zero and shuffled connectivity and [random sites](figure7/network/figure7_random_inputs.m) on empirical connectivity. |
| Table S1 | [figure5_main(Tasks="incremental")](figure5/figure5_main.m) | Each neural feature set added to the four covariates. See [incremental statistics](figure5/helpers/report_increment.m). |
| Table S2 | [figure5_main(Tasks="unsteady")](figure5/figure5_main.m) | Six Unsteady neural-only models and a separate covariate baseline. |
| Note 1 | [figure7_supplement(Section="stability")](figure7/figure7_supplement.m) | Resting fixed points, continuous eigenvalues and Euler stability. |

After `figure2_supplement(Section="coherence")`, render the optional PDF with Python and ReportLab using `python figure2/helpers/plot_s2.py /path/to/Steady-unsteady/Results/S2_coherence_three_datasets`.

## Figure 7 spatial comparison and Supplementary Note 1

Run these commands from the project folder after configuring the [data paths](config/project_paths.m).

```matlab
setup_paths();
spatial = figure7_main(Section="spatial");
equilibria = figure7_supplement(Section="stability");
disp(equilibria(ismember(equilibria.Beta,[.111 .11125 .11150 .11175]),:))
```

The first command after setup writes four correlations and percentile intervals to `Figure7/Main/spatial_agreement.tsv` under the figure results root. The second writes `Figure7/Supplement/Note1/equilibria.tsv`. Both accept `OutputDirectory` for a custom destination. The older [split-sample analysis](figure7/helpers/figure7_heldout_validation.m) is retained for provenance only and does not produce the manuscript estimates.

## Figure 5 tests

The main command exports point estimates and fixed-prediction comparisons. These calls select the additional analyses. The full-refit SVM test and nested reaction-time models are computationally expensive.

```matlab
figure5_main(Tasks="classification",Plot=false);
figure5_svm_permutation(Workers=0);
figure5_main(Tasks="rt",Plot=false);
figure5_main(Tasks="incremental",Plot=false);
figure5_main(Tasks="unsteady",Plot=false);
figure5_main(Tasks="identification",Plot=false);
```

For Supplementary Table 2, use `Figure5/Supplement/Unsteady_RT/model_performance.tsv` for Q² and MSE and join `comparison_vs_confound.tsv` by Model for ΔQ², P and q. The baseline has no comparison row. The file `predictions.tsv` contains 47 participants × 7 models. Unsteady fold checkpoints reside in `Figure5/checkpoints/unsteady_rt`. Keep the same underlying inputs for every restart.

The [full-refit test](figure5/helpers/figure5_svm_permutation.m) uses 10,000 within-participant permutations and saves batches under `Figure5/Supplement/Blocked_SVM`. `Workers=0` selects serial execution. The first call writes its input file. Use `InputFile` and `OutputDirectory` for a separate archive. `figure5_main(PlotsOnly=true)` and `figure5_supplement(PlotsOnly=true)` read existing tables. Fixed-alpha curves and cross-validation heatmaps are optional via `AlphaSweep=true` and `Heatmaps=true` on the supplement.

## Citing and reusing results

Cite the associated article and identify the exact code release or commit, figure, entry point and options used. For a source-data value, record the workbook, sheet and row identifiers. S20 uses the combination of condition, SC, band and input layout. When using the network assignments, also cite the [CAB-NP reference](figure7/network/atlas_source/README.md).

## Outputs

The defaults in [project_paths](config/project_paths.m) are relative to the data root.

| Folder | Contents |
| --- | --- |
| `Results` | Intermediate estimates, including cached spectra and HRF fits. |
| `Figure_Results/FigureN` | Main and supplementary numeric tables. Figure 5 also stores checkpoints here. |
| `Figure_Panels/FigureN` | Individual plots, cortical views and color scales. |

The figure numbers follow this revision. Several archived MAT filenames retain earlier numbers for compatibility. In particular, the network files named `figure6_*.mat` belong to **Figure 7**. Use fresh output folders when switching between revisions or changing cohort definitions. Keep generated outputs private until participant information and data permissions have been reviewed.

The [MIT license](LICENSE) covers the authors’ code. The [atlas source and license](figure7/network/atlas_source/README.md) accompany the network assignment table. External toolboxes and study data retain their own terms.
