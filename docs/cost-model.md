# Predicting execution cost

The model predicts log latency in nanoseconds. For amortized selection,
training labels include one preparation divided by the reuse count.
Only completed, validated screening observations can guide a query.
Confirmation, final evaluation and future measurements are separate.

## Inputs

The fixed 29 columns in `nova_tune::model::features` are:

* Natural logs of M, K and N, log1p of matrix FLOPs, M/N and K/N.
* Log1p of planned workspace, accepted group count, physical operation
  count, direct dispatch count and log1p of pool tasks.
* Worker count (zero for direct), log1p of threshold and grain, and a
  strategy code for rows, tiles, dynamic or columns.
* Logical lane width, microtile rows and columns, cache tile M, N and K,
  Mnk indicator, principal column tail fraction and six kernel indicators.

Dimensions use the first projection for an FFN. FLOPs include both products.
A pointwise chain uses K = 1 and zero matrix FLOPs. Absent tile dimensions
are zero. Hardware constrains the population rather than supplying a
machine identifier to the model. The strategy code imposes an ordinal
approximation. Logical lanes say nothing about actual instructions issued.

## Fit and acquisition

For positive observed time T and normalized row x, the objective is

```text
sum (ln(T) - intercept - x · weights)^2 + lambda * sum weights^2
```

Each fit centers features using training means and divides by population
standard deviations. Near-constant columns use unit scale. The intercept
equals mean log time and receives no penalty. The independent FP64 solver
factors the regularized Gram matrix using Cholesky and triangular solves.
It accepts 2–4,096 rows and 1–64 columns, and rejects non-finite inputs,
invalid regularization, nonpositive targets or invalid pivots. Standardizing
inputs and using positive ridge regularization help with collinearity.
The Gram matrix can still amplify poor conditioning.

Guided search starts with the control and an available direct baseline,
then fills the first four observations by seeded exploration. At positive
multiples of five completed trials it explores again. Other queries fit
eight bootstrap samples with replacement using lambda = 1. Each model
standardizes its own sample. The acquisition score is mean predicted log
time minus half the population standard deviation across models. The
lowest score wins, breaking ties by canonical ID. The spread is an
exploration heuristic. It carries no calibrated probability interpretation.
A low feature budget, insufficient data or numerical failure records a
diagnostic and uses the next seeded unmeasured candidate.

## Evaluating prediction

The [comparison harness](../crates/nova-tune/examples/compare_search.rs)
fits a separate single ridge model to independently evaluated medians.
It uses three distinct tests, always within a session.

1. For seen shapes, every fourth canonical ID starting at zero is excluded
   from training. Repetitions of an ID stay together.
2. For unseen shapes, the full development set trains the model. Predictions
   for the reserved shapes precede fresh tuning and receive no updates from
   the reserved results.
3. For a held-out graph family, only standalone matrix observations train
   the predictor before scoring the reserved FFNs.

Exponentiating returns a latency estimate on the original scale. The
[report](../scripts/tuning_report.py) computes absolute and squared errors,
absolute log error, median absolute percentage error, average-rank Spearman
correlation, top-k overlap divided by k and predicted-choice regret. k is
the smaller of three and half the test population rounded down, with a
minimum of one. Correlation is omitted when ranks are constant. Repeated
fits and scoring times have separate columns. A good prediction on this
small, structured domain cannot establish performance on another CPU.
See [empirical results](tuning-benchmarks.md).
