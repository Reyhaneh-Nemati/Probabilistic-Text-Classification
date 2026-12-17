# Task 07 walkthrough — Paired statistical validation

## What this task asks

Task 04 measured three classifiers on the same held-out SMS messages. Task 07 asks how precisely we can estimate their differences. We predefine all three pairwise accuracy comparisons, use spam F1 as a descriptive secondary measure, and report a sensitivity check that keeps similar messages together. For each comparison, a positive difference favors the first named model.

### Pairing and the CLT interval

For each message, check whether model A was right and whether model B was right. Subtract the second indicator from the first. A message contributes +1 if only A got it right, −1 if only B got it right, and 0 if they were both right or both wrong. The mean is exactly A's accuracy minus B's accuracy. An uncertainty estimate from those differences accounts for the fact that both models saw the same messages.

The paired CLT interval uses `mean ± 1.96 * standard_error` at 95%. Standard error is the sample standard deviation of the paired differences divided by the square root of the message count. The approximation assumes independent sampling units and an approximately normal sampling distribution for the mean. Very few discordances can make the approximation weak even when the total test set is large.

### Paired bootstrap and dependence

A bootstrap replicate samples 774 test rows with replacement and includes both predictions and the label for each sampled row. Within that sample, compute A minus B for accuracy and F1. F1 uses the confusion counts for the whole sample, so we recompute it on every replicate. After 10,000 replicates, the 2.5th and 97.5th percentiles form the interval.

Closely related spam templates may behave alike. For sensitivity, compare unique token sets with Jaccard similarity, the intersection size divided by the union size. Link messages with at least four distinct tokens each and similarity at least 0.8. A chain of linked messages forms one group. Resample groups as units and keep all messages in each drawn group. Each replicate still calculates accuracy per message. These are heuristic groups based on text, so group resampling can assess sensitivity to the detected templates.

The final audit also applies the same similarity rule across partitions. It looks for test messages with a match in training or validation and recomputes the accuracy differences on the 745 test messages with no detected match. The full test set remains the primary sample.

### Exact McNemar test, Type I and Type II errors, and power

Take the messages where exactly one prediction was correct. Call their count `m`. Under equal accuracy and independent matched units, the first model's wins among these messages follow `Binomial(m, 0.5)`. If A alone wins five messages and B alone wins none, the probability of getting all five wins in either direction under the null is `2*(1/2)^5 = 0.0625`. For general counts the code adds the probabilities in the smaller tail, doubles that probability for the two-sided test, and caps it at one.

There are three predeclared accuracy comparisons. Bonferroni divides family alpha 0.05 by three, giving a per-test cutoff of about 0.0167. Equivalently, multiply an unadjusted p-value by three, cap it at one, and compare with 0.05. The reported confidence intervals have individual 95% coverage.

Type I error is the probability of rejecting when the null holds. With a discrete binomial distribution, the actual size can be below the cutoff. Type II error is the probability of failing to reject under a **specified** alternative. Power is one minus Type II error. For this demonstration, hold the discordant count fixed and assume the first model wins 75% of discordant cases under the alternative. The code sums binomial probabilities over the same rejection region under both distributions. This calculation describes the test's sensitivity at that discordant count and hypothetical win rate.

## Source code line by line in execution order

- **Imports.** `math` provides combinations, logarithms, exponentials and accurate summation. `NormalDist` supplies the normal quantile. NumPy handles arrays and simulation.
- **`align_predictions()`.** Compare each prediction dictionary's keys with the true-label keys. A mismatch raises an error. Sort the shared IDs and use three list comprehensions to fetch matching labels and predictions. Convert each list into an array, then return the arrays together.
- **`paired_clt_interval()`.** Convert the input differences to floats and check there are at least two entries in a vector. `.mean()` gives the effect. `.std(ddof=1)` gives the sample standard deviation, which is divided by `sqrt(n)`. `inv_cdf((1+level)/2)` returns the critical normal value. Multiply it by standard error and return the mean, standard error, and endpoints.
- **`_f1_from_counts()`.** Calculate the denominator `2*TP+FP+FN`. `np.divide(..., out=..., where=...)` divides in entries with positive denominators and leaves the other entries at zero.
- **`bootstrap_intervals()` input and counts.** Convert true labels and predictions to Boolean vectors. The shape check requires a prediction from each model for every label. `== truth` produces one correctness flag per row. Convert those flags into integers before subtracting. `column_stack()` makes one row per message with eight columns. They are the message count, paired accuracy difference, A's TP/FP/FN flags, and B's TP/FP/FN flags.
- **`bootstrap_intervals()` optional grouping.** Check one group identifier per message. `np.unique(..., return_inverse=True)` produces the group list and a compact group index for each row. `np.add.at()` adds message-count rows into their matching groups, including cases where several messages share a group. The resulting count matrix has one row per group.
- **`bootstrap_intervals()` sampling and return.** Allocate one slot per replicate for accuracy and F1. Run 250 replicates at a time to keep memory small. `rng.integers()` draws shared row indices for each replicate. `counts[indices]` retrieves complete paired rows and `.sum(axis=1)` adds counts within each replicate. Transpose the totals to unpack one vector per count column. Divide paired correctness differences by the total number of messages in each replicate. Recompute each F1 from its counts and subtract. `np.quantile(..., [0.025, 0.975])` returns the two percentile endpoints, and `.tolist()` makes them JSON-ready.
- **`mcnemar()`.** Convert the two correctness inputs to Boolean arrays. `first_correct & ~second_correct` selects A-only wins, and the mirrored expression selects B-only wins. Sum those counts to get `m`. The tail loop adds `math.comb(m, k)` for every count at or below the smaller observed count. There are `2**m` equally likely sequences of fair discordances. Divide the sum by that number, double it, then cap at one. With zero discordances the test returns one.
- **`mcnemar_power()`.** Check that the input count and probabilities are in range. Accumulate exact binomial coefficients from the lower tail until doubling that tail would exceed alpha. Save the largest rejecting lower-tail count. With no rejecting count, the cutoff sentinel stays at −1. Symmetry gives the upper tail. Compute actual Type I error by summing the null probabilities at those counts. The alternative calculation uses `log(comb) + k*log(p) + (m-k)*log(1-p)` for each rejecting count. Exponentiate each log mass and sum with `math.fsum()`. Return the critical counts, actual Type I error, Type II error, and power.

[Inference source](src/sms_spam/inference.py)

## Experiment code in order

- **Imports and constants.** Use the existing data pipeline and fitted model classes. The script root locates default paths. `COMPARISONS` defines the three model pairs and their direction before scoring.
- **`template_groups()`.** Convert each message into a token set. Start every message in its own group. Skip token sets smaller than four. Compare each eligible pair once by using `range(i)`. If intersection divided by union reaches 0.8, increment the matching pair count and replace every existing member of the earlier group with the later group's ID. This merges whole groups and preserves transitive links.
- **`shares_template()` and `template_matches()`.** The first helper implements the minimum token count and Jaccard rule. The second makes a dictionary from each word to the indices of development messages containing it. For each test message, gather candidate indices for its words and use `any()` to check whether any candidate meets the rule. The resulting Boolean arrays mark training and validation matches. Their union, inverted with `~`, selects the rows for the sensitivity comparison.
- **`save_plot()`.** Make one axis. Each loop iteration reads an accuracy bootstrap interval and draws it as a horizontal line in percentage points. Plot the point estimate on that line's row. Mark zero, add model-pair labels, put the first pair at the top, then save and close the figure.
- **`main()` setup.** Parse the dataset and output folders. Fix the seed, bootstrap repetitions, family level, per-test level, and the hypothetical alternative. Load through the existing deduplication and split functions. Tokenize the training set and sorted test messages, collect labels and stable IDs, and fit vocabulary on training text.
- **`main()` predictions.** Train logistic regression on the count matrix with Task 03's selected settings. Fit Bernoulli and Multinomial MAP on the same training messages. A positive logistic logit predicts spam. For the other models, take the second probability and compare it with 0.5. Zip each vector with the message IDs to make model prediction dictionaries.
- **`main()` dependence and comparisons.** Compute test groups and group sizes, then initialize the seeded random generator. For each predeclared comparison, align by ID, create the two correctness vectors, and subtract them. Get the two exact discordances and p-value. Scale the p-value by three and cap at one. Use the existing classification metrics on the model decisions for precision, recall and F1. Save the CLT interval, both bootstrap results, McNemar output, rejection decision, and the conditional power calculation. Print the accuracy difference and adjusted p-value.
- **`main()` output.** Record the dataset checksum, settings, counts of exact duplicates and near-duplicate groups, and the results for each pair. The two `mkdir()` calls prepare the output locations. Write standard indented JSON with the results, render the figure, and print the saved path. The file's final guard calls `main()` when run as a script.

[Experiment script](experiments/07_paired_validation.py)

## Tests and hand checks

The empty `__init__.py` lets unittest discover Task 07. The test file imports unittest, NumPy comparison helpers, and `product()` to enumerate all possible fair win/loss sequences for a small exact test.

1. **Alignment.** Provide dictionaries with different insertion orders. Check that returned arrays follow sorted message IDs, then verify that missing or different IDs raise an error.
2. **CLT.** Give differences `[1, 0, -1, 0]`. The mean is zero, sample variance is 2/3, and standard error is `sqrt(1/6)`. Check the endpoints using the normal critical value.
3. **Identical predictions.** Bootstrap identical decisions and verify that both accuracy and F1 intervals collapse to zero. Verify that McNemar gives p = 1.
4. **Group bootstrap.** Each group has one win per model and equal F1 contributions. Resampling whole groups therefore produces zero differences in every replicate.
5. **Exact tail and model swap.** Five discordances in one direction give `2/32 = 0.0625`. Reversing model order swaps the win counts and preserves the p-value.
6. **Power.** At alpha 0.05 and six discordances, only six wins in one direction reject. Type I error is `2/64`, power at alternative 0.75 is `0.75**6 + 0.25**6`, and Type II error plus power equals one. With no discordances, rejection is impossible.
7. **Independent exact check.** Enumerate the 64 possible fair sequences for six discordances. An observed five wins is tied or exceeded in extremeness by win counts 0, 1, 5, and 6. Check that the function matches that fraction.
8. **Cross-partition templates.** Check three messages against a development fixture. A four-of-five token match passes, a three-of-six overlap fails, and a two-token match fails the minimum size.

[Tests](tests/task_07/test_inference.py)

## Run and present the results

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
..venv\Scripts\python.exe -m unittest discover -s tests/task_07 -v
..venv\Scripts\python.exe experiments/07_paired_validation.py
```

In the presentation, start with Logistic vs Multinomial MAP. Logistic alone got six messages right, and MAP alone got eight right. The difference is `(6-8)/774 ≈ -0.26` percentage points. Show how the paired interval crosses zero, then give the adjusted p-value. Explain the practical trade-off using the saved confusion counts. Logistic blocked one legitimate message and missed 13 spam messages, while MAP blocked three legitimate messages and missed nine spam messages. The choice depends on the costs of those errors. [Interval plot](results/figures/07_paired_accuracy.png) · [Full results](results/tables/07_paired_validation.json)
