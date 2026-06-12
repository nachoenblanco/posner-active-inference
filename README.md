# Precision-Weighted Attentional Orienting: Posner Cueing Task & Active Inference

This repository contains the data, analysis pipeline, and computational models (POMDP) for the study investigating how adult attachment profiles modulate precision-weighting during spatial orienting in a modified Posner Cueing Task with eye-tracking.

## Repository Structure

- `data/preprocessed/`
  - Contains the clean trial-by-trial dataset with behavioral Reaction Times (RTs), ocular metrics (pupil dilation, microsaccades), and ECR attachment scores.
- `scripts/task/`
  - PsychoPy script used for stimulus presentation and Tobii eye-tracker integration.
  - Calibration routines.
- `scripts/preprocessing/`
  - Python scripts used to merge raw Tobii data with PsychoPy logs, filter anticipatory responses, and build the master dataset.
- `scripts/modeling/`
  - MATLAB & SPM12 scripts used to formalize the Active Inference Partially Observable Markov Decision Process (POMDP).
  - Implements the Ridge Regression likelihood mapping to estimate the spatial prior (`cue_val`) directly from continuous empirical RTs.
- `scripts/analysis/`
  - Python scripts for statistical analysis and plotting of behavioral, physiological, and computational results.
- `results/parameters/`
  - Computed maximum-a-posteriori parameters (e.g., `cue_val`, `w_intero` baseline) for each participant.

## Requirements
- **MATLAB R2021a+** with the **SPM12** toolbox installed for model inversion.
- **Python 3.9+** with `pandas`, `numpy`, `scipy`, `seaborn`, and `matplotlib` for data handling and plotting.

## Usage
1. To replicate the parameter estimation, run `scripts/modeling/Estimate_posner_covert.m` in MATLAB. Ensure the `data/` path is correctly referenced.
2. To replicate statistical plots, execute `python scripts/analysis/generate_plots.py`.

