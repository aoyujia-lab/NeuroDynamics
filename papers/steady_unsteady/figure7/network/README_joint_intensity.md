# Figure 7 joint input-intensity and gain sweep

```matlab
figure7_joint_intensity_workstation
```

Input amplitude runs from 0 to 0.5 in steps of 0.05. For each gain independently, the grid spans 0 to 1 for alpha, 0 to 0.5 for beta and 0 to 1 for r0. Each starts with 31 points and includes the reference value. The model uses empirical structural connectivity and delivers input to VIS and SMN parcels. For each gain configuration, Steady and Unsteady simulations share the zero-input Rest reference with the same seed. After removing duplicate configurations, the full sweep has 1,932 configurations and 20 seeds.

New runs save under `results/simulation_results_joint_intensity_0to0p5_step0p05` in this folder. See the [workstation instructions](README.md) for the existing archive lookup, output overrides and smoke runs.

The full run writes `joint_simulation_status.tsv` and `figure6_joint_intensity_results.mat`. The per-seed files also contain coherence. In the saved grid, `plan.joint{g}` indexes configurations by gain value, input amplitude and task. `g = 1, 2, 3` refers to alpha, beta and r0, and the task index is 1 for Steady and 2 for Unsteady. Both tasks point to the same Rest configuration at zero input. `plan.baseline` maps each configuration to its matched Rest. Status codes 0, 1 and 2 denote unfinished, valid and numerically invalid runs. Unfinished and invalid values are exported as NaN.
