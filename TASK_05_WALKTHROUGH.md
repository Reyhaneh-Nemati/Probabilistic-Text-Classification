# Task 05 walkthrough — Calibration and decision costs

## What we are computing

Task 03's logistic regression gives each SMS a logit, a real-valued score. Sigmoid turns it into a spam probability. Task 04 measured the quality of those forecasts on the held-out test set. Task 05 takes the same model settings and asks two questions. Do the probabilities line up with observed frequencies, and how should we act when blocking a legitimate message costs more than missing a spam message?

### Calibration and temperature

A well-calibrated probability of 0.8 means that about 80% of messages receiving that forecast are actually spam. A reliability diagram groups probabilities into intervals. For each occupied interval, its horizontal coordinate is the average predicted probability and its vertical coordinate is the fraction actually labeled spam. The diagonal is perfect agreement. The saved bin counts help interpret points based on few messages. ECE averages vertical gaps weighted by the number of messages per bin.

Temperature scaling transforms each logit `z` into `z / T` before applying sigmoid:

| Temperature | Effect on scores | Probability for logit 2 |
|---|---|---:|
| 1 | Original score | 0.881 |
| 2 | Scores move toward zero | 0.731 |
| 0.5 | Scores move away from zero | 0.982 |

Any positive `T` preserves score order and the sign of each logit. That preserves the decision at probability 0.5, with a tie assigned to ham. Other thresholds can change decisions. The code tries 161 positive temperatures from 1/16 to 16, equally spaced on a log scale. It starts with `T=1` and accepts a candidate only if it lowers **validation** log loss. Test labels are used to measure the fitted temperature's performance.

### Derive the decision threshold

Let `p` be the spam probability. Flagging a message as spam risks a false positive with probability `1-p` and cost 10. Letting it through risks a false negative with probability `p` and cost 2. Correct decisions cost zero.

| Decision | Expected cost at probability `p` |
|---|---:|
| Flag as spam | `10 * (1-p)` |
| Let through as ham | `2 * p` |

Flagging has lower expected cost when `10 * (1-p) < 2 * p`, or `p > 10/12 = 5/6`. At equality both actions have the same expected cost, and our implementation chooses ham. For `p=0.8`, the two expected costs are 2 and 1.6, so we choose ham. For `p=0.9`, they are 1 and 1.8, so we choose spam.

The **empirical mean cost** uses actual outcomes. Count false positives and false negatives and calculate `(10 * FP + 2 * FN) / number_of_messages`. The Bayes rule minimizes expected cost when the probabilities match the true conditional risks. The curve shows observed cost on this test sample. We mark the theoretical threshold and 0.5 for comparison.

## Source code, statement by statement

### `calibration.py`

| Code | Explanation |
|---|---|
| Module docstring and imports | Describe the file, import NumPy, and reuse Task 03's stable sigmoid and logit-based BCE. |
| `def temperature_probabilities(logits, temperature):` | Define the conversion for a supplied temperature. |
| `if not np.isfinite(temperature) or temperature <= 0:` | Reject infinity, NaN, zero, and negatives. `raise ValueError(...)` stops the call with a readable error. |
| `return sigmoid(np.asarray(logits, dtype=float) / temperature)` | Convert lists to numeric arrays, divide each score by the same temperature, and return spam probabilities. |
| `def fit_temperature(logits, labels):` | Define the one-parameter fit. Its inputs come from validation in the experiment. |
| `logits = np.asarray(...)` and `labels = np.asarray(...)` | Enable NumPy shape and value checks. |
| The shape and value checks | Require one finite score per label and at least one pair. `np.isin(labels, [0, 1]).all()` checks every label. |
| `best_temperature = 1.0` and `best_loss = binary_cross_entropy(logits, labels)` | Start from the unscaled model so the selected validation loss can never be higher than its original value. |
| `for temperature in 2.0 ** np.linspace(-4, 4, 161):` | Create evenly spaced exponents, raise two to each exponent, and visit those 161 candidate temperatures. |
| `loss = binary_cross_entropy(logits / temperature, labels)` | Measure this candidate using the scaled logits and the same labels. |
| `if loss < best_loss:` and the two assignments | Save a candidate and its loss when it improves the current best. `float()` converts a NumPy scalar to a Python float. |
| `return best_temperature` | Return the selected scalar for use on later messages. |

[calibration.py](src/sms_spam/calibration.py)

### `decision.py` and the shared metrics

| Code | Explanation |
|---|---|
| Imports | Use NumPy for finite-cost checks and reuse Task 04's confusion counts. |
| `cost_threshold(...)` and `costs = [...]` | Group the two cost inputs so they can be checked together. |
| The cost validation and `raise ValueError(...)` | Require finite nonnegative costs and a positive total to divide by. |
| `return false_positive_cost / sum(costs)` | Return the cutoff from the expected-cost calculation above. |
| `empirical_cost(...)` and `counts = classification_metrics(..., threshold)` | Apply the supplied cutoff using the shared strict greater-than rule and count outcomes. |
| `fp = ...` and `fn = ...` | Read the two confusion counts that incur a cost. |
| `total = false_positive_cost * fp + false_negative_cost * fn` | Weight each mistake by its cost and add the two contributions. |
| `return {...}` | Return the error counts, total cost, and cost per message. |
| `classification_metrics(..., threshold=0.5)` | Accept a cutoff parameter so the experiment can recycle the same confusion-count function at every threshold. |
| `reliability_bins(...)` | Validate the paired arrays and bin count, then multiply each probability by the bin count and truncate to a bin index. The minimum keeps probability 1 in the last bin. The loop selects one bin at a time and saves its index, count, fraction of samples, mean probability, and spam rate. Empty bins have no row. |
| `expected_calibration_error(...)` | Take the same rows the diagram uses, multiply each gap by the bin's fraction, then sum the weighted gaps. |

[decision.py](src/sms_spam/decision.py) · [metrics.py](src/sms_spam/metrics.py)

## Experiment code in order

- **Imports and `ROOT`.** The standard library reads flags, handles paths, hashes the dataset, and writes JSON. NumPy provides threshold values. Matplotlib's Agg backend saves files from the terminal. The project imports reuse the loader, splitter, vectorizer, model, and metric functions. `Path(__file__).resolve().parents[1]` locates the repo root.
- **`save_plots()`, first figure.** `plt.subplots()` returns a figure and its axis. The first `axis.plot()` draws the diagonal using two pairs of coordinates. The loop gets each model's occupied reliability bins. Its two list comprehensions extract the x and y values. `axis.set()` labels and bounds the axes. `legend()` displays line labels, `savefig()` writes the PNG, and `plt.close()` releases the figure.
- **`save_plots()`, second figure.** Repeat the figure setup for threshold and mean cost. The two `axvline()` calls mark 0.5 and 5/6. Label the axes, save the PNG, and close the figure.
- **`main()`, setup.** `ArgumentParser` accepts dataset and output paths. `parse_args()` stores the supplied values or defaults. Set seed 42 and ten calibration bins. Load, deduplicate, and split the dataset. The six list comprehensions extract aligned token lists and labels for each partition. Build the vocabulary from training tokens.
- **`main()`, scoring.** Construct the logistic model with Task 03's rate-1 mini-batch settings and call `fit()` on the training count matrix. `decision_function()` produces the validation logits. Pass those and their labels to `fit_temperature()`. Then score the test count matrix using the same fitted model.
- **`main()`, comparing forecasts and decisions.** Set the two assignment costs, compute the Bayes threshold, and take a sorted union of 101 thresholds with that cutoff. Loop over scale 1 and the fitted temperature. For each, compute probabilities and save test BCE, Brier score, ECE, and reliability bins. The inner loop reuses the same probabilities at each cutoff. `{"threshold": float(threshold), **result}` puts the threshold and all cost fields into one dictionary. Print a short metric comparison.
- **`main()`, outputs.** The summary records the dataset checksum, split and bin settings, temperature, validation loss before and after, costs, and test results. Make the output directories. `json.dumps(..., indent=2, allow_nan=False)` creates readable standard JSON and `write_text()` saves it. Call `save_plots()`, print the fitted parameters and file path, and use the bottom `__name__` guard to run `main()` when invoked directly.

[Experiment script](experiments/05_calibration_and_cost.py)

## Tests and hand checks

The imports provide logarithms, the unittest framework, NumPy comparison helpers, and the functions the four tests exercise. `unittest.TestCase` supplies the assertions. The empty `__init__.py` lets the full suite find this directory.

1. **Temperature identity and order.** Use logits `[-2, 0, 2]`. At temperature 1, `assert_array_equal()` compares the outputs with the original sigmoid. At temperature 2, `np.diff()` subtracts neighboring probabilities and the assertion requires both differences to be positive. The final assertion checks the threshold decisions, including the zero-logit tie.
2. **Fit a known temperature.** Four validation examples share logit 2 and three are spam, so the log-loss optimum is probability `3/4`. Its logit is `log(3)`, so `2/T = log(3)` gives `T = 2/log(3)`. The assertion allows for the distance between grid points. The next comparison checks that the fitted temperature lowers loss on the fixture.
3. **Reliability and ECE.** Input probabilities `[0, 0.25, 1]` fall into two bins. The first has mean forecast 0.125 and observed spam rate 0.5. The second has mean forecast 1 and observed rate 0. The dictionary assertion checks all coordinates and weights. ECE is `(2/3)*0.375 + (1/3)*1 = 7/12`.
4. **Threshold cost.** Assert that the formula gives 5/6. At this threshold, the ham example at 0.9 is flagged and the two spam examples at 0.8 and exactly 5/6 are missed. The total is `10+2*2=14`, or `14/3` per message. At 0.5 all three are flagged, leaving one false positive and total cost 10.

[Task 05 tests](tests/task_05/test_calibration_and_decision.py)

## Run and read the results

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_05 -v
.\.venv\Scripts\python.exe experiments/05_calibration_and_cost.py
```

Start the presentation with the reliability diagram. Explain what one point means, then say that validation selected `T=0.8409` and test ECE fell from 0.0194 to 0.0104. Next derive 5/6 from the two costs and open the threshold curve. At 5/6 scaling reduced the number of missed spam messages from 28 to 25, with zero false positives in both runs. The observed cost at 0.5 was lower on this split. The theoretical cutoff applies to correctly estimated conditional probabilities, and the measured cost is specific to these fitted forecasts and test messages. [Reliability diagram](results/figures/05_reliability.png) · [Threshold cost](results/figures/05_threshold_cost.png) · [Full results](results/tables/05_calibration_and_cost.json)
