# Structured conditional PINN for temperature-dependent PEM electrolyzer voltage dynamics

MATLAB code, datasets and trained networks for a structured conditional physics-informed neural
network (CPINN) that predicts the terminal voltage of a PEM electrolyzer cell over short time intervals.
The physics comes from the equations of a second-order equivalent circuit with a
temperature-dependent reversible voltage and ohmic resistance:

- a **state subnetwork** reconstructs the two RC branch voltages from (t, I, U_c1,0, U_c2,0);
- a **voltage subnetwork** additionally receives the temperature T and returns the cell voltage;
- **exponential gates** built from the branch time constants impose the initial states exactly, so
  that long trajectories are obtained by **sequential rollout** of short windows without mismatch.

The networks are trained from the residuals of the circuit equations; an optional supervised term
uses labelled voltages.

## Requirements

MATLAB R2025b (earlier releases with `dlarray` support should work) with the Deep Learning,
Optimization and Statistics and Machine Learning toolboxes. Simulink is needed only to generate new
datasets (`gen_dataset`). The figure script needs Python 3 with numpy, scipy, pandas and matplotlib.

## Repository layout

```
cpinn_setup.m            adds src/ and simulink/ to the path, returns the folders
src/
  train_cpinn.m          training (Adam + L-BFGS, restartable, warm start, label mask)
  eval_cpinn.m           rollout evaluation on the scenarios below
  gen_dataset.m          collocation dataset for a training interval factor alpha (Simulink)
  make_noisy_dataset.m   copy of a dataset with Gaussian noise on the labelled voltages
  make_mismatch_dataset.m  labels of an aged plant (drifted parameters), noise, scarce labels
experiments/
  model_list.m           every network of the study and its training options
  run_datasets.m         datasets for alpha = 1, 2 and noisy-label copies
  run_training.m         trains every network of model_list (days on a CPU)
  run_evaluation.m       evaluates every network -> results/
  run_drift_experiments.m  adaptation of the trained model to an aged plant (warm start)
figures/
  export_rollouts.m      rollout trajectories for the figures
  make_figures.py        figures from results/ and figures/rollouts.mat
simulink/PEM_EEC_3.slx   circuit model used to label the datasets
data/                    dataset_alpha5.mat, dataset_alpha10.mat (12.7 MB each)
models/                  trained networks (no checkpoints)
results/                 evaluation summaries
```

## Quick start

```matlab
cpinn_setup();                                   % from the repository root
[res, summary] = eval_cpinn('models/a5_3x64_seed42.mat');   % about 40 s
```

Reproduce the evaluation of every network and the figures:

```matlab
run experiments/run_evaluation.m                 % about 30 min, writes results/
run figures/export_rollouts.m
```
```
python figures/make_figures.py
```

Retrain (optional): `run experiments/run_datasets.m`, then `run experiments/run_training.m`
(set `GROUPS = {'alpha'}` etc. before running to train only one study).

## Data

Each dataset contains 6280 episodes. An episode fixes the current I, the temperature T and the
initial branch voltages U_c1,0, U_c2,0, and carries 500 collocation points in [0, T_train]
(t = s^2.5 T_train with s uniform in [0, 1]). Every fifth point carries the cell voltage simulated
with `simulink/PEM_EEC_3.slx`.

- `X_phys`: [t, I, U_c1,0, U_c2,0, T] at every collocation point.
- `X_data`, `Y_data`: the labelled points and their voltages.
- `episode_table`: the sampling block of each episode.

The episodes are drawn in six blocks: global random, edges and corners, quasi-steady, current sweeps,
temperature sweeps, and temperature neighborhoods. The same episodes are used for every alpha;
T_train = alpha · max(tau_1, tau_2).

## Trained networks

`models/<name>.mat` contains `params_to_save` (weights) and `trainingConfig` (options, scaling and
circuit parameters). Names:

| Name | Network |
|---|---|
| `a5_3x64_seed42` | main model: two subnetworks of 3 × 64 neurons, alpha = 5 |
| `a{1,2,5,10}_3x128_seed42` | training interval study (3 × 128) |
| `a5_single_3x128`, `a5_single_3x183` | single shared network |
| `a5_data_clean`, `a5_data_noise{1,5,10}mV` | residuals + labelled voltages (noise sigma) |
| `a5_dataonly_*`, `a5_dataalg_*` | without the dynamic residuals: data only / data + algebraic relation |
| `a5_{2,3,4}x{32,64,128}_seed{42,7,123}` | network size and seed study |

## Evaluation scenarios (`eval_cpinn`)

Every rollout scenario lasts 100·tau_1 = 60.6 s for every alpha. The reference is the exact
solution of the circuit, which agrees with the Simulink model to 3e-7 V.

| ID | Scenario |
|---|---|
| S1 | in-range rollout, windows of T_train |
| S2 | in-range rollout, windows of T_train/20 |
| S3 | quasi-continuous current and temperature profile, windows of 0.1 s |
| S4 | out of distribution: 30 % of windows up to 1.5 I_max, 30 % up to 8 K outside the temperature range |
| S5 | one call up to 2 T_train (beyond the training interval) |
| CB | common benchmark: inputs change every 10·tau_1, error on a 1 ms grid |

## Citation

N. Elkasmi, M. Sabamehr, M. Serra, C. Batlle. A structured conditional physics-informed neural
network with exact initial-state embedding for temperature-dependent PEM electrolyzer voltage
dynamics. Manuscript under review. The full reference will be added here on publication.

## License

MIT License, see [LICENSE](LICENSE).
