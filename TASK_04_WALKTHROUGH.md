# Task 04 walkthrough — Model evaluation and information theory

## What this task asks

Tasks 02 and 03 produced models that turn an SMS into a probability of spam. Task 04 asks what those probabilities are worth. We compare three classifiers with a text-free baseline on the same 774 held-out messages. The baseline uses only the training spam rate. The model settings were fixed before this comparison. We use both label metrics and probability metrics because they answer different questions.

### Hard decisions

Each message gives us its true label `y` and forecast `p`, the probability of spam. For the label metrics, predict spam when `p > 0.5`. Exactly `0.5` predicts ham. TP counts spam we flag, FP counts ham we flag, TN counts ham we leave alone, and FN counts spam we miss.

| Metric | Question | Formula |
|---|---|---|
| Accuracy | How many decisions were correct? | `(TP + TN) / total` |
| Precision | Of the messages flagged as spam, how many were spam? | `TP / (TP + FP)` |
| Recall | Of the real spam messages, how many did we find? | `TP / (TP + FN)` |
| F1 | How do precision and recall balance? | `2 * TP / (2 * TP + FP + FN)` |

We report zero when a precision, recall, or F1 denominator is zero. For example, the baseline predicts ham for every message because the training spam rate is about 12.43%. It gets most messages right thanks to the class imbalance, and catches zero spam.

### Probability forecasts

- **Binary cross-entropy, or log loss.** Find the probability given to the true label. For true spam use `p`, and for true ham use `1-p`. Take its negative natural log and average. More confident correct forecasts get smaller loss. An assigned probability of zero for the true outcome gives infinite loss.
- **Brier score.** Average `(p-y)²`. For labels `[0, 1]` and forecasts `[0.25, 0.75]`, both squared errors are `0.25² = 0.0625`. Both true-label probabilities in that example are `0.75`, so log loss is `-log(0.75)`.
- **Expected calibration error, or ECE.** Group spam probabilities into ten equal-width bins. In each occupied bin compare the average spam forecast with the fraction that was actually spam. Weight the absolute difference by the fraction of all samples in that bin. For two bins and three pairs `(y, p)` equal to `(0,0), (1,0.25), (0,1)`, the lower bin has gap `|0.125-0.5|=0.375` and weight `2/3`. The top bin has gap 1 and weight `1/3`. The result is `7/12`. A constant forecast can have very small ECE if it matches the overall prevalence. Brier and log loss also account for the quality of individual forecasts.

### KL and mutual information

**KL divergence** from a known target distribution `P` to a forecast `Q` is the weighted sum of `log(P_i / Q_i)` with weights `P_i`. It is the extra expected cross-entropy above the entropy of `P`. Outcomes with target probability zero contribute zero. A positive target probability paired with a forecast probability of zero gives infinite KL.

**Mutual information** between context `X` and label `Y` is `H(Y) - H(Y|X)`. This compares the true marginal label distribution with the true conditional distribution. In the SMS experiment, `baseline BCE - model BCE` compares two fitted predictors on one sample. That difference shows how much the fitted model improved over our fitted baseline. The true per-message conditional distribution would require more information than the single observed label.

The script demonstrates the distinction with two equally likely synthetic contexts. In the first, the true spam probability is 0.25 and the forecast is 0.40. In the second, those probabilities are 0.75 and 0.60. The true marginal is 0.50. True mutual information is `0.693147 - 0.562335 = 0.130812` nats. The imperfect forecast improves on the marginal by only `0.693147 - 0.612192 = 0.080955` nats. The remaining `0.049857` is the average conditional KL. This exact identity holds in the example because the baseline is the true marginal and the target distributions are known.

## Source file line by line

Keep the source open next to this table. Blank lines separate blocks. Line numbers refer to the current file. [metrics.py](src/sms_spam/metrics.py)

| Lines | What the Python does |
|---|---|
| 1, 3 | The docstring describes the module. `import numpy as np` makes NumPy available as `np`. |
| 6–8 | Define the shared input helper. Convert labels to an array and predictions to a floating-point array. |
| 9–10 | `.ndim` counts axes, `.size` counts entries, and `.shape` describes dimensions. Reject empty, mismatched, or non-vector inputs. |
| 11–13 | `np.isin` checks each label. The two comparisons joined by `&` check each probability is in range. `.all()` requires every entry to pass. Return the two arrays. |
| 16–18 | Define classification evaluation, validate inputs, then produce a Boolean prediction per row. `True` means spam. |
| 19–22 | Make one mask per confusion outcome. `&` combines conditions element by element and `~predicted` flips the Boolean prediction. Summing a mask counts its true entries. `int()` gives a Python integer. |
| 23–26 | Return a dictionary. The first four fields save raw counts, and accuracy divides correct decisions by the number of labels. |
| 27–30 | Each inline `if ... else` divides only when the denominator is nonzero. The F1 expression follows by substituting the precision and recall equations into their harmonic mean. Close the dictionary. |
| 33–35 | Define probability log loss, validate the inputs, then use `np.where(condition, when_true, when_false)` to select the probability given to each observed label. |
| 36–38 | If any true-label probability is zero, return infinity. Otherwise return the negative average of the log probabilities as a Python float. |
| 41–43 | Define Brier, validate the arrays, then subtract label from forecast, square each error, and average. |
| 46–49 | Define ECE with ten bins by default. Validate the arrays and require at least one bin. |
| 50 | Multiply by the number of bins and truncate to an integer bin index. `np.minimum` places a forecast of 1 in the final bin instead of giving it an extra bin. |
| 51–54 | Start the running error at zero. Visit each bin index. Use a Boolean mask to select its forecasts and count them. |
| 55–58 | Skip empty bins. Inside an occupied bin, take the difference between average forecast and average label, then take its absolute value. The average label is the observed spam rate. Weight the gap by the bin's fraction of the rows, add it to the total, and return the total. |
| 61–63 | Define the baseline. Reuse the binary validation helper for training labels and discard its second return value using `_`. `np.full(size, labels.mean())` fills a vector of the requested length with the training spam fraction. |
| 66–70 | Define KL. Convert both probability distributions to floats and check that they have the same vector shape. |
| 71–73 | Validate each distribution in turn. Its entries must lie in the unit interval and its sum must be close to one within NumPy's rounding tolerance. |
| 74–76 | Make a mask for outcomes with positive target mass. If an outcome selected by that mask has zero forecast probability, return infinity. |
| 77–78 | Compute the log ratio as a difference of logs on selected outcomes. Multiply each term by its target probability and sum. |

## Experiment file line by line

The experiment runs the shared metrics once per model. The printed line is a quick check and the JSON holds the full numbers. [04_evaluation.py](experiments/04_evaluation.py)

| Lines | What the Python does |
|---|---|
| 1, 3–8 | Describe the script, then import command-line parsing, hashing, JSON, path handling, and NumPy. |
| 10–17 | Import the existing Task 01 loader, cleaner, splitter, and feature builders, the Task 03 logistic model, the Task 04 metric functions, and the Task 02 Naive Bayes model. |
| 19 | Resolve this script's path and go up to the repository root. |
| 22–25 | Define the synthetic example. Each array row is a conditional distribution for one context, ordered ham then spam. `target` is known by construction and `forecast` is the prediction we want to measure. |
| 26–27 | Average each column across contexts to get the true label marginal. Using that same distribution for target and forecast gives its entropy, the text-free loss. |
| 28–29 | Weight logs by true outcome probabilities, sum across labels using `axis=1`, then average the two contexts. Line 28 uses the true distributions as the forecasts and line 29 uses the imperfect distributions. |
| 30 | `zip(target, forecast)` pairs the matching context rows. Calculate KL for each pair and average them. |
| 31–40 | Return the target and forecast as JSON-ready lists along with the three losses, their differences, and mean KL. |
| 43–47 | Define `main()`. `ArgumentParser` reads `--dataset` and `--output` as paths. `parse_args()` stores the values or the defaults. |
| 49–52 | Set the original split seed and ten ECE bins. Read, deduplicate, and reproduce the three partitions. `_` discards the cleaning audit reported in Task 01. |
| 53–57 | Build token lists and aligned label lists from train and test. Fit column numbers using training words. |
| 59 | Construct Bernoulli and fit its presence and absence probabilities using training messages. |
| 60 | Fit Multinomial MAP, the Multinomial setting with the lowest validation loss in Task 02's default comparison. |
| 61–62 | Use Task 03's lowest-validation-loss logistic settings. Encode training tokens into a count matrix and fit the weights. |
| 64–69 | Construct one forecast vector per method. The baseline returns a constant vector. Each Naive Bayes list comprehension uses `[1]` to select its spam probability. Logistic regression takes the test count matrix and already returns one spam probability per row. |
| 70–72 | Compute the baseline loss using the test labels. Create a result dictionary and loop through each model's name and forecast. |
| 73–75 | Compute the confusion counts and hard-label metrics. Compute the probability loss separately. Store the number if finite and the string `"infinity"` otherwise so the output is valid JSON. |
| 76–78 | Add Brier, ECE, and the difference between baseline and model loss. Positive reduction means the model improves on the baseline. |
| 79–80 | Store the completed result under its model name. Print a short terminal line. `:.2%` formats accuracy as a percentage and `:.4f` prints four decimal places. |
| 82–90 | Assemble the saved output. Hash the raw dataset bytes to identify it. Record the seed, test size, bin count, training prior, model results, and synthetic example. |
| 91–94 | Join the chosen output root with the filename, create any missing parent directories, write indented JSON with UTF-8 encoding, and print its location. `allow_nan=False` requires standard JSON numbers. |
| 97–98 | The entry-point guard calls `main()` when you run this file as a script. |

## Test file line by line

These are six small tests, each built around quantities you can calculate without the SMS dataset. The empty `tests/task_04/__init__.py` makes the folder discoverable from the full test suite. [test_metrics.py](tests/task_04/test_metrics.py)

| Lines | What the Python checks |
|---|---|
| 1–9 | Import Python's log and infinity values through `math`, the test framework, NumPy assertions, and the seven Task 04 metric functions. |
| 12–14 | Create a `TestCase` class. Discovery calls methods starting with `test_`. This first test gives the classifier five true labels and five probabilities. The `0.5` spam example is predicted ham. |
| 15–18 | Compare the dictionary with the four hand-counted confusion cells and the four hand-calculated metrics. A wrong cell or formula fails the check. |
| 20–24 | Use two true ham examples that are both predicted ham. Accuracy is one. Loop through precision, recall, and F1 to check the zero-denominator convention. |
| 26–29 | Give the probability metrics two labels and forecasts whose true-class probabilities are both 0.75. `assertAlmostEqual` tolerates rounding when comparing the computed values with the formulas. |
| 30–33 | Check perfect forecasts, then forecasts that give probability zero to both true outcomes. Loss reaches infinity and Brier reaches one. |
| 35–37 | Check the two-bin calculation from the concepts section. An exact probability of one belongs to the upper bin. The test also checks that the bin with two rows gets more weight. |
| 39–40 | One of four training labels is spam. Request two forecasts and check both equal 0.25. |
| 42–47 | Compare a distribution to itself and verify zero KL. Compute KL against a uniform forecast independently using the two log ratios, then check the result is positive. |
| 48–51 | Check zero target mass, then a forecast of zero on positive target mass. Finally use `assertRaises` to check that a forecast summing to 0.75 is rejected. |

## Run and present the results

Run from the repository root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_04 -v
.\.venv\Scripts\python.exe experiments/04_evaluation.py
```

In the presentation, start with the baseline's 87.60% accuracy and zero spam recall. Then show the observed confusion counts and compare Multinomial MAP's F1 of 0.9355 with logistic regression's lower log loss of 0.0686. These metrics answer the hard-decision and probability questions above. Finally, use the synthetic two-context calculation to show exactly why forecast loss reduction differs from true mutual information. [Saved experiment results](results/tables/04_evaluation.json)
