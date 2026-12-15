# Task 06 walkthrough — Label shift, sampling, and total variance

## What this task asks

Task 05 calibrated SMS spam forecasts and compared decisions under unequal costs. Task 06 asks what happens when spam becomes more or less common. We use the same trained classifier and change the prevalence in a simulation. Then we estimate expected loss when our sample comes from a different prevalence. Finally, we interpret a small ensemble as a probability mixture and check the laws of total expectation and variance.

### 1. Correct a posterior when only the label prevalence changes

Let `s` be the original spam prior and `t` the new spam prior. Under **label shift**, the kinds of texts seen within ham and within spam follow the same class-conditional distributions. The class frequencies change. Bayes' rule gives posterior odds as the likelihood ratio times prior odds. The likelihood ratio is shared between source and target, so multiply the original posterior odds by `(t/(1-t)) / (s/(1-s))`. In log space, add the target prior log-odds and subtract the source prior log-odds.

For `s=0.2`, `t=0.5`, and an original spam probability of 0.4, the prior-odds multiplier is `1/0.25=4`. The original posterior odds are `2/3`, so the corrected odds are `8/3`, giving probability `8/11`. The correction is exact under label shift when the original posterior is exact. Here we use logistic forecasts calibrated on validation, an estimate of that posterior.

We draw the class first using the chosen target prevalence, then draw a message uniformly from that held-out class pool with replacement. Original and corrected forecasts are scored on the same sampled messages. Since prevalence sets a sampling probability, the observed spam fraction fluctuates around it.

### 2. Estimate target loss from a proposal sample

`P` is the target distribution, and `Q` is the distribution we actually sample. Here `P` has 50% spam. We try proposals with 50%, 10%, and 2% spam. Use a single fixed loss for each held-out message throughout this experiment. The ordinary sample mean estimates the proposal expectation. To estimate the target expectation, multiply each sampled message's loss by its class weight `P(class) / Q(class)`, then average. Because the within-class sampler is shared, the class ratios are also the importance weights for individual messages.

For a two-outcome toy problem with losses `[1, 3]`, target `[1/2, 1/2]`, and proposal `[3/4, 1/4]`:

- The exact target mean is `(1/2)*1 + (1/2)*3 = 2`.
- A sample with three first outcomes and one second outcome has raw mean `(1+1+1+3)/4 = 1.5`.
- Its weights are `[2/3, 2]`. The weighted mean is `(3*(2/3)*1 + 2*3)/4 = 2`.

The denominator is the sample size. Each term in the expectation contains a factor `Q` from sampling, which cancels its `1/Q` weight. This gives an unbiased estimator under coverage. When `Q(spam)=0.02`, a spam observation represents weight `0.5/0.02=25`, and a single large spam loss can move an estimate considerably. When `Q(spam)=0`, no number of draws from that proposal can recover the spam contribution. For the toy losses, the covered ham part alone is `0.5*1=0.5` and the target mean is 2. The code raises an error for that proposal.

The SMS experiment computes the exact target mean for the fixed held-out pools by mixing class-specific mean losses. It runs 1,000 trials for each proposal and sample size. Empirical bias is the mean estimate minus this reference. Sample variance is the spread of estimates across trials. RMSE is the square root of the mean squared error against the reference.

### 3. Total expectation and variance for the ensemble

Hold one message fixed. Choose one of three fitted classifiers uniformly and take its spam probability `p`. Then draw a binary outcome with that probability. Conditional on the model, the outcome's mean is `p` and its variance is `p*(1-p)`. The unconditional mean is the average of the model probabilities. Total variance adds the average conditional variance and the variance of the conditional means. Directly, the unconditional binary outcome has variance `mean*(1-mean)`.

For two equally likely models with probabilities 0.2 and 0.8, the mean is 0.5. Both conditional variances are 0.16. The variance of the two means is 0.09, so total variance is 0.25. We verify the same calculation with the three SMS classifiers and simulate 100,000 draws.

## Source code, statement by statement

### `shift.py`

- The docstring describes the purpose and the import provides NumPy operations.
- `def correct_logits(logits, source_prior, target_prior):` takes the scores and two prevalences. The chained comparisons require both priors to lie strictly between zero and one so their log-odds are finite. The error makes that input requirement explicit.
- `np.log(prior) - np.log1p(-prior)` calculates `log(prior/(1-prior))`. The two assignments compute this for source and target.
- `np.asarray(logits, dtype=float)` supports a scalar, list, or array. The return adds one constant to every logit.

[shift.py](src/sms_spam/shift.py)

### `sampling.py`

| Code | Explanation |
|---|---|
| Module docstring and NumPy import | Describe the helpers and import array operations. |
| `sample_class_indices(labels, spam_prior, size, rng)` | Convert labels to an array. `flatnonzero(labels == label)` returns indices of the rows belonging to that class. `rng.random(size) < spam_prior` samples the class. The two `rng.choice()` calls sample with replacement from each pool, and `np.where()` selects the sampled index matching each class draw. `size` can be a pair of dimensions for repeated experiments. |
| `importance_weights(target, proposal)` | Convert the input distributions to floats and check their shapes. The loop checks that each vector has nonnegative entries and sums to one. The support check raises when a positive target mass has no proposal mass. Allocate a zero vector, select the positions covered by the proposal, and divide only at those positions. |
| `importance_estimate(losses, classes, weights)` | Use sampled numeric classes as indices into the weights. Multiply the resulting array by the matching losses, then average the last axis. That axis is the observations within a trial, so a matrix returns one estimate per trial. |
| `mixture_moments(probabilities)` | Convert the model probabilities to floats. Take their mean, average their individual Bernoulli variances, and compute their population variance. Return those quantities, the direct marginal Bernoulli variance, and the sum of the within- and between-model components. |

[sampling.py](src/sms_spam/sampling.py)

## Experiment code in order

- **Imports and `ROOT`.** The standard library reads flags, handles paths, hashes the dataset, and writes JSON. NumPy performs simulation. Matplotlib's Agg backend writes a chart. Project imports reuse Task 01 preprocessing, Tasks 02 and 03 models, Task 04 metrics, and Task 05 calibration and costs. `Path(__file__).resolve().parents[1]` locates the repo root.
- **`label_shift_experiment()`.** Start a result list and visit the four target prevalences. Draw held-out row indices. Use those same indices to select labels and original logits. Add the prior adjustment to obtain corrected logits. Record the input prevalence, sampled prevalence, and sample size. Loop over the two forecasts. Sigmoid produces probabilities for Brier, ECE, and the 5/6 cost rule. Logit-based BCE computes loss without probability rounding. Save both sets of metrics in one row.
- **`estimate_summary()`.** Take the average estimate, subtract the exact target mean for empirical bias, and calculate sample variance using `ddof=1`. Subtract the target from each estimate, square, average, and take the square root for RMSE.
- **`importance_sampling_experiment()`.** Calculate one fixed loss per message with the same stable loss formula as Task 03. Compute the two class means and use `target @ class_means` for the exact target reference. The nested loops choose a proposal and sample size. Request a matrix of indices shaped `(repetitions, sample_size)`. `.mean(axis=1)` gives the raw estimate for each trial, while `importance_estimate()` supplies the weighted estimate for the same observations. Save both summaries, the weights, and the theoretical bias of the raw estimator. The toy support check calls the weighting helper with all proposal mass on ham, records its exception, and reports the target mean and the part that ham-only sampling covers.
- **`ensemble_experiment()`.** Fit Bernoulli and Multinomial MAP on the same training messages. Get their spam probabilities for one fixed message and add the supplied logistic probability. `rng.integers(...)` chooses a uniform model index for each trial. Compare an independent uniform random number with its probability to draw the binary outcome. Save the probability vector, theoretical moments, and simulated mean and variance.
- **`save_plot()`.** Create two axes. The left loop plots log loss by target prevalence for the two forecasts. The right loop groups the weighted estimator RMSE by proposal and plots it against sample size, with a logarithmic horizontal axis. Axis labels and legends identify the comparisons. `savefig()` writes the PNG and `plt.close()` releases the figure.
- **`main()`.** Parse dataset and output paths, then recreate the seed-42 split. Extract token lists and aligned labels. Fit vocabulary and logistic weights on train, and fit the temperature on validation logits. Divide the test logits by that temperature and set the source prior from training labels. Create the seeded random generator and pass it to the three experiments in order. For the ensemble, `argmin(abs(validation_logits))` picks the validation message whose logistic score is closest to zero. Save its ID, with no message text in the results. Finally create the output directories, save the summary and figure, and print the paired loss results. The bottom `__name__` check runs `main()` when you invoke the file directly.

[Experiment script](experiments/06_shift_and_sampling.py)

## Tests and hand checks

The empty `__init__.py` makes the test folder discoverable. The test file imports `math.log`, NumPy, unittest, and the tested functions. Each `test_` method is an independent example.

| Test | What each assertion checks |
|---|---|
| Equal priors | Compare the corrected vector with the input exactly, since the log-odds adjustment is zero. |
| Prior odds | Convert 0.4 to log-odds, shift 0.2 to 0.5, and use sigmoid to check the hand-calculated `8/11`. |
| Sample pools | Use a seeded generator and prevalence 0 or 1 to request 30 observations entirely from each class. Check length and class membership. |
| Importance mean | Give the weighting function a sample with exact proposal frequencies. It returns 2, the exact target mean. Identical proposal and target produce unit weights, giving raw and weighted means of 1.5. |
| Missing support | Use `assertRaisesRegex()` to check the exception for target spam mass with zero proposal spam mass. |
| Ensemble | Check the mean, direct variance, two variance components, and their sum using the 0.2 and 0.8 example. `assertAlmostEqual()` allows rounding differences. |

[Tests](tests/task_06/test_shift_and_sampling.py)

## Run and present the results

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_06 -v
.\.venv\Scripts\python.exe experiments/06_shift_and_sampling.py
```

Start with the `8/11` hand calculation. Then show log loss at 50% spam before and after prior correction. For sampling, show why the 2% proposal gives spam weight 25 and compare the errors at 100 and 1,000 examples. Finish with the ensemble variance decomposition. The JSON has exact experiment settings, probability scores, costs, and raw and weighted estimator summaries. [Plot](results/figures/06_shift_and_sampling.png) · [Results](results/tables/06_shift_and_sampling.json)
