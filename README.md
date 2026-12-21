# PCAL

MATLAB implementation of **Prior-Corrected Anchor Learning with Direct Discrete Partitioning for Multi-View Clustering**.

## Introduction

PCAL jointly learns view-specific anchor matrices, a shared anchor representation, and discrete cluster assignments within a unified optimization framework.

By introducing regularized view-specific correction matrices, PCAL enables a shared structural prior to adapt to heterogeneous views. A discrete factorization term directly connects anchor representation learning with cluster assignment, avoiding additional spectral clustering post-processing.

## Requirements

- MATLAB R2024b (recommended)
- Statistics and Machine Learning Toolbox
- Deep Learning Toolbox
- Parallel Computing Toolbox (recommended for parallel execution)

## Repository Structure

| File | Description |
|------|-------------|
| `demo_PCAL.m` | Main demonstration script |
| `PCAL.m` | Core implementation of PCAL |
| `Dataset/` | Example multi-view dataset |
| `tools/` | Clustering evaluation functions |

## Usage

Download this repository and set the project root directory as the current folder in MATLAB.

Run the following command:

```matlab
demo_PCAL
```

The script automatically loads the Caltech101-20 dataset, performs clustering, and reports the mean and standard deviation of the evaluation metrics over ten runs.

Experimental results are automatically saved in the `Results/` directory.

## Dataset

The Caltech101-20 dataset is included as an example.

| Dataset | Samples | Views | Clusters |
|---------|---------|-------|----------|
| Caltech101-20 | 2386 | 6 | 20 |

The dataset contains the following variables:

- `X`: Multi-view feature matrices stored in a cell array.
- `Y`: Ground-truth labels used to determine the number of clusters and evaluate clustering performance.

## Parameter Settings

The default parameters for Caltech101-20 are listed below.

| Parameter | Value | Description |
|-----------|-------|-------------|
| `m` | 60 | Number of anchors |
| `alpha` | 10000 | Prior alignment weight |
| `beta` | 10000 | Prior correction regularization weight |
| `lambda` | 10 | Discrete factorization weight |

## Reproducibility

The default experiment uses ten random seeds.

```matlab
seeds = 11:20;
```

For a single demonstration run, change the above setting to:

```matlab
seeds = 11;
```

The optimization settings are summarized below.

| Setting | Value |
|---------|-------|
| Maximum iterations | 100 |
| Convergence tolerance | 1e-3 |
| K-means maximum iterations | 100 |
| K-means replicates | 5 |
| Number of runs | 10 |

## Experimental Results

The following results were obtained on Caltech101-20 using the default parameter settings and random seeds.

| Dataset | ACC | NMI | Purity | F-score |
|---------|-----|-----|--------|---------|
| Caltech101-20 | 0.5679 ± 0.0410 | 0.6092 ± 0.0178 | 0.7337 ± 0.0138 | 0.5907 ± 0.0594 |

Results are reported as mean ± standard deviation over ten runs.

The average running time was 3.9262 seconds per run. Running time includes initialization, optimization, and label extraction, excluding data loading and evaluation metric computation.

Numerical results and running time may vary slightly across MATLAB versions and hardware configurations.

## Acknowledgments

This implementation builds upon the publicly available PALCS codebase. We sincerely thank the original authors for sharing their implementation.