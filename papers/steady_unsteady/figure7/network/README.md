# Figure 7 workstation simulations

Run MATLAB from this directory. You can copy the directory to another workstation. It includes the model functions, connectivity matrix, stimulus timing CSV and `Glasser360_CABNP_networks.tsv` atlas.

MATLAB needs Signal Processing Toolbox for the simulations and Parallel Computing Toolbox for parallel runs.

```matlab
figure7_joint_intensity_workstation
figure7_simulation_workstation
```

The structural controls use the default gains α = 0.5, β = 0.25 and r₀ = 0.56. Each seed has nine configurations: Rest, Steady and Unsteady for empirical SC, zero SC and strength-matched shuffled SC. The two tasks use 1 s pulses at amplitude 0.25. Each task is compared with the zero-input Rest from the same seed and SC. The [joint workflow](README_joint_intensity.md) varies one gain and input amplitude at a time.

The structural-control run saves to `results/simulation_results_sc_default_0p25/full` and uses seeds 1–20 to match the archived control tables. Completed seeds in that directory are reused.

The control script checks for a matching full joint-intensity archive in this folder's `results` directory. If that archive is elsewhere, set `joint_results` to the directory containing its `analysis_definition.mat` and `seed_*.mat` files. Finished empirical-SC configurations with matching simulation settings are reused. With three empirical configurations reused per seed, the script runs six new configurations per seed.

Full runs finish seeds in the order listed in `F.seeds`. Workers simulate different configurations of the active seed, and the MATLAB client checkpoints each configuration as it finishes. Set `F.n_workers = 0` for serial execution. Use a fresh directory for a different gain grid or model.

Set `F.run_mode = 'smoke'` to run four configurations for one seed. Set it back to `'full'` before the complete simulation. Resuming a full run reuses the completed seed configurations in the same output directory.

To update an existing joint-intensity archive, set `F.output_root` in the joint script to the parent of its existing `full` directory. Keep the original `analysis_definition.mat` and `seed_*.mat` files together. The script reuses the saved model and grid and retains completed Rest and Steady results. Unsteady configurations with different pulse widths or onsets are rerun with 1 s pulses at the recorded onsets.

Each run writes `analysis_definition.mat` and `seed_*.mat`. Copy `figure6_simulation_results.mat` from the completed control run to the analysis computer. Use [figure7_main.m](../figure7_main.m) and [figure7_supplement.m](../figure7_supplement.m) to produce the MATLAB panels. Use `ControlResults` to specify the copied control file's directory.

Each completed seed is available immediately as `full/seed_NNN.mat`. The progress log prints `Seed N complete`, and the file's `done` vector records the status of each configuration.

## Supplementary Figure 20

The fourth configuration moves the stimulated sites while keeping empirical connectivity. [Site selection](funcs/figure7_random_sites.m) aligns the atlas to the structural matrix by parcel ID. A local MT19937 stream with seed 9200 plus the simulation seed draws 49 left and 50 right parcels without replacement. Overlap with VIS/SMN is allowed. Each of the 20 layouts is paired with one noise seed. Both streams stimulate all selected sites. Rest, Steady and Unsteady share the same layout and noise seed.

### Check or plot the published values

From the project root, run the following commands. Omit `OutputDirectory` and set `Plot=false` for an in-memory check.

```matlab
setup_paths();
[T,sites,power] = figure7_supplement(Section="s20",OutputDirectory=fullfile(tempdir,"s20_replay"));
```

The [summary function](../helpers/figure7_s20.m) checks the seeded layouts and uses the [workbook](../../Source%20Data%20by%20Figure/Supplementary%20Figure%2020.xlsx) for this quick path. Its three output tables correspond to the Change in power, Random sites and Random power sheets. The default supplementary panel run also uses this workbook for S20 unless both archives are supplied. The original SC-only diagnostic plots are retained separately.

### Rebuild from the model

Run `figure7_simulation_workstation` in this network directory first. The following step uses the complete structural-control archive, including model settings, empirical weights and recorded onsets. It runs 60 additional simulations and can be expensive. Use a fresh output folder on the first run. The [runner](figure7_random_inputs.m) validates checkpoints before resuming.

```matlab
network = string(pwd);
controls = fullfile(network,"results","simulation_results_sc_default_0p25","full");
random = fullfile(network,"results","random_inputs");
figure7_random_inputs(controls,random);
```

For existing archives, skip simulation. Set `controls` to the directory containing `figure6_summary.mat` or `figure6_simulation_results.mat` and `random` to the directory containing the 60 files named `seed_NN_cK.mat` with K = 1, 2, 3. From the project root, run the following commands.

```matlab
setup_paths();
[T,sites,power] = figure7_supplement(Section="s20",ControlResults=controls, ...
    RandomResults=random,OutputDirectory=fullfile(tempdir,"s20_model"));
verify_release(ControlResults=controls,RandomResults=random);
```

The archive mode derives all four configurations independently of the workbook. Each contrast averages the 261 non-input parcels for that layout and subtracts its matched Rest. The one-sided periodogram uses 512 FFT points at 0.5 Hz. Integrated power sums the nearest bin and its two neighbours at 1/12 and 1/8 Hz, multiplied by the frequency step. Tables report BOLD². The figure multiplies values by 10⁶. Bars show pointwise 95% t intervals over the 20 paired differences with 19 degrees of freedom. Noise and location variability are coupled in this design.

The export writes `s20_contrasts.tsv`, `s20_random_sites.tsv`, `s20_random_power.tsv` and, when plotting is enabled, `S20.pdf`. The final verification compares all seeds, locations, condition-level random powers, mean contrasts and confidence limits with the release workbook.
