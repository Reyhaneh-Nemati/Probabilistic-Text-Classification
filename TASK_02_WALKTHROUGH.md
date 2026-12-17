# Section 02 walkthrough

## Follow one message

Section 01 gave us normalized messages, train/validation/test membership, a tokenizer, and a vocabulary. Section 02 reuses those functions. A tokenized message like `["win", "win", "free"]` might map to vocabulary indices `[2, 2, 1]`.

- **Bernoulli** uses the set `{1, 2}`. Each vocabulary word is a yes/no question. If the remaining vocabulary word is `call`, Bernoulli multiplies evidence for `free` present, `win` present, and `call` absent.
- **Multinomial** uses both occurrences of index 2. The likelihood of the ordered token sequence under a class is `P(win | class) * P(win | class) * P(free | class)` for a fixed choice of word probabilities. For an unordered bag, the multinomial count factor is the same across classes and cancels in the posterior.
- Both models start with `P(class)` estimated from the training label counts. After combining prior and likelihood for each class, normalize the two scores to get ham and spam probabilities.

## Read the source

All model code is in [naive_bayes.py](src/sms_spam/naive_bayes.py). The shared preprocessing lives in [data.py](src/sms_spam/data.py) and [features.py](src/sms_spam/features.py).

### `NaiveBayes.__init__` and `_indices`

`__init__` runs when you create the model. It validates and stores the vocabulary, model kind, estimator, and positive smoothing parameter. The vocabulary maps tokens to column numbers. `_indices(document)` loops over the tokens and keeps each token's column number if it is in the vocabulary. For `["win", "unknown", "win"]` and a vocabulary where `win` is column 2, it returns `[2, 2]`. An unknown token contributes no likelihood term.

### `fit(documents, labels)`

Think of `fit()` as filling in the tables that prediction will look up later. With ham `call call`, ham `call free`, and spam `free win win`, the class counts are `[2,1]`, so the prior is `[2/3,1/3]`. With columns `[call,free,win]`, Bernoulli fills the count rows `[2,1,0]` and `[0,1,1]`. Multinomial fills `[3,1,0]` and `[0,1,2]`. The first counts documents containing each word. The second counts every occurrence. Fitting turns those tables into probabilities, saves their logs, and returns the same model object. Scoring a new message is a later call.

| Class | Number of messages | Bernoulli counts | Multinomial counts |
|---|---:|---|---|
| Ham | 2 | `[2, 1, 0]` | `[3, 1, 0]` |
| Spam | 1 | `[0, 1, 1]` | `[0, 1, 2]` |

Trace the ham column for `call`. Bernoulli sees it in two messages, so Beta(1,1) smoothing gives `(2 + 1) / (2 + 2) = 3/4`. Its absence probability is `1/4`. Multinomial sees three occurrences out of four ham tokens, so MLE gives `3/4`. Those matching numbers come from different counts. With the Multinomial posterior mean and `alpha=2`, the ham count row becomes `[5, 3, 2]` after adding two to each entry. Dividing by 10 gives a fitted `call` probability of `5/10`.

After fitting, the model holds `self.log_prior` for the two classes, `self.probabilities` and `self.log_probabilities` for the vocabulary, and a model-specific table. Bernoulli stores `self.log_absence` for absent-word scores. Multinomial stores `self.posterior_parameters` for integrated sequence prediction. `return self` is why `model = NaiveBayes(...).fit(train, labels)` both fits and assigns the object in one line. Later, `model.predict_proba(["win", "win"])` uses those fitted tables to predict that message.

1. Verify the documents and labels line up and contain both classes. `np.bincount(labels, minlength=2)` returns one document count per class. Divide by the total, then take logs to get `self.log_prior`.
2. Make `counts` with shape `(2, vocabulary_size)`. Row 0 is ham and row 1 is spam. `zip(documents, labels)` pairs each message with its label. Bernoulli loops over `set(indices)` and adds one per present word. Multinomial uses `Counter(indices).items()` and adds the actual number of occurrences.
3. For Bernoulli, divide `counts + alpha` by `class_counts[:, None] + 2 * alpha`. The denominator uses document counts, and the two pseudocounts represent presence and absence. `[:, None]` changes the class-count shape from `(2,)` to `(2, 1)`, so each class uses its own denominator across all vocabulary columns. A Bernoulli row contains separate yes/no probabilities and does not have to sum to one. Each word's presence and absence probabilities sum to one.
4. For Multinomial, save the posterior parameters `counts + alpha`. Normalize `counts` for MLE, `counts + alpha` for the posterior mean, or `counts + alpha - 1` for an interior MAP. The MAP branch checks that every posterior parameter is greater than one before using that formula. `sum(axis=1, keepdims=True)` gets one denominator per class while keeping the column dimension. Each Multinomial row sums to one.
5. Cache log probabilities with `np.log()`. `np.errstate(divide="ignore")` suppresses the warning for the intentional case `log(0) = -inf`. `return self` lets the experiment construct and fit a model on one line.

Example with token counts `[3, 1, 0]` and Dirichlet parameter 2 per word:

| Estimator | Values before normalization | Result |
|---|---|---|
| MLE | `[3, 1, 0]` | `[3/4, 1/4, 0]` |
| MAP | `[4, 2, 1]` | `[4/7, 2/7, 1/7]` |
| Posterior mean | `[5, 3, 2]` | `[5/10, 3/10, 2/10]` |

### `log_scores(document, integrated=False)`

The output is two values, one per class, containing the log prior plus log likelihood.

- **Multinomial.** `self.log_probabilities[:, indices]` selects every requested token column for both classes. If the indices are `[2, 2, 1]`, column 2 is selected twice. `.sum(axis=1)` adds within each class.
- **Bernoulli.** Turn the message's indices into a set. Start with a copy of the two log priors, then loop over every vocabulary column. If the column is present, add its presence log probability to each class. Otherwise add its absence log probability. Fitting computes both log probabilities directly from the smoothed counts, which preserves very small absence probabilities when presence rounds to one. For the message `["free"]` in the three-word example, the result is the log prior plus `log(1-P(call)) + log(P(free)) + log(1-P(win))` within each class. `[:, index]` selects the two entries for that word, one for ham and one for spam.
- **Integrated Multinomial.** Call `dirichlet_predictive` once for ham and once for spam. Add the corresponding prior to each result.

### `dirichlet_predictive(tokens, parameters)`

Copy the class's posterior parameters. For each token, take its current count divided by the current total, add its log to the score, then increment both the token count and the total. The copy keeps the trained parameters unchanged when the next message is scored.

Suppose the posterior starts at `[2, 1]` and the first token appears twice. The first draw contributes `2/3`. After seeing it, the temporary parameters are `[3, 1]`, so the second contributes `3/4`. Multiplying gives `1/2`. A fixed plug-in posterior mean gives `(2/3)^2 = 4/9`. We are updating token evidence **within a message under each candidate class**.

### `posterior_from_log_scores(scores)` and `predict_proba(document)`

`predict_proba` gets the class log scores and calls the normalization function. Normalization subtracts the larger score, exponentiates, and divides by the sum. Subtracting the same number keeps the relative weights unchanged while making the larger exponential exactly 1. For scores `[-10000, -10000]`, subtracting the maximum gives `[0, 0]`, then `[1, 1]`, then `[0.5, 0.5]`. If both scores are `-inf`, the model has no posterior for that message and the function raises an error.

**Smoothing versus logs.** Smoothing changes the probabilities. It gives vocabulary words with zero class counts a positive probability. Logs change how we calculate with those probabilities. In the experiment's numerical example, `0.01 ** 500` and `0.02 ** 500` both round to zero, while `500 * log(p)` keeps them distinguishable.

## Read the experiment

[02_naive_bayes.py](experiments/02_naive_bayes.py) compares five configurations. Here is `main()` in order:

1. `ArgumentParser` reads `--dataset`, `--seed`, `--alpha`, and `--output`. The default Dirichlet parameter is 2. The script requires `alpha > 1` so the comparison always includes an interior MAP. The Bernoulli Beta parameter is fixed at 1.
2. `read_messages` and `deduplicate` reuse the Section 01 data pipeline. `stratified_split(clean, args.seed)` reproduces the same split at seed 42. The next list comprehensions extract training tokens, training labels, and validation tokens. `fit_vocabulary(train)` sees only training documents.
3. Construct and fit the Bernoulli model. The dictionary comprehension over `("mle", "map", "mean")` builds and fits three Multinomial models using the same data. The fifth configuration reuses the mean model's fitted Dirichlet parameters and sets `integrated=True` during prediction.
4. `configurations` pairs names, models, and integrated flags. The loop calls `evaluate` for each one and saves its two returned objects. `summaries[name]` gets aggregate metrics and `predictions[name]` gets message IDs and spam probabilities.
5. `summary` gathers the dataset hash, settings, vocabulary and validation sizes, metrics, and diagnostics. `write_json` creates the output folder as needed and writes lists and dictionaries as indented JSON.
6. Create the figure directory, call `save_figure`, and print coverage and accuracy for each configuration. The final `__name__` guard runs `main` when you invoke the script directly.

**`evaluate`** loops over validation token lists and their original message records. If both scores are impossible, it saves `None` for the spam probability and counts the message in `all_classes_impossible`. Otherwise it normalizes the scores and uses `argmax()` to predict the higher probability, with ties going to index zero. For true-label log loss, `np.logaddexp(*scores)` calculates the log of the sum of both class weights, and subtracting the true class's log score gives the loss. A true-class score of `-inf` implies infinite log loss. The summary uses JSON `null` in that case and records the count explaining it. Accuracy divides by the number of messages that received a score.

### Trace the experiment line by line

| Code | How to read it |
|---|---|
| `ROOT = Path(__file__).resolve().parents[1]` | Start at this file, get its absolute path, and go up from the script to the repo root. With a `Path`, `/` joins path parts. |
| `ArgumentParser(description=__doc__)` and `add_argument(...)` | Use the file's opening docstring as help text. Define each option's default and conversion type. `parse_args()` stores the selected values in `args`. |
| `if not np.isfinite(args.alpha) or args.alpha <= 1:` | Reject infinity, NaN, and values at or below 1. `parser.error(...)` prints the message and exits. This experiment needs the interior MAP formula to work even for zero counts. |
| `clean, _ = deduplicate(read_messages(args.dataset))` | Read messages, remove duplicates, and unpack the result. The underscore is a conventional name for the audit value this script does not use. |
| `splits = stratified_split(clean, args.seed)` | Get train, validation, and test membership with the same seeded splitter as Task 01. |
| `[tokenize(message.text) for message in splits["train"]]` | Build one token list per training record. The labels comprehension follows the same order, so `labels[i]` belongs to `train[i]`. Validation token lists follow the validation records in the same way. |
| `vocabulary = fit_vocabulary(train)` | Assign columns to the words seen in train. Each model sees the same mapping. |
| `NaiveBayes(...).fit(train, labels)` | Construct the model, fill in its probability tables, and return the fitted object. The Multinomial comprehension does this once per estimator. |
| `for name, model, integrated in configurations:` | Unpack each tuple. For the last two configurations the fitted object is shared. Only the flag switches between fixed posterior-mean scoring and integrated sequence scoring. |
| `summaries[name], predictions[name] = evaluate(...)` | Store the two outputs under the display name. One contains totals and metrics. The other contains one ID and spam probability per validation record. |
| `hashlib.sha256(args.dataset.read_bytes()).hexdigest()` | Convert a hash of the raw input bytes to printable text, so the report identifies the exact input file. |
| `write_json(...)`, `save_figure(...)`, and `print(...)` | Write the summary and per-message scores, then the chart, then display a short result for each model in the terminal. The bottom `if __name__ == "__main__":` calls `main()` when you run the script directly. |

Inside `evaluate()`, `zip(documents, messages)` pairs the token list used to predict with the record used to check the answer. `np.isneginf(scores).all()` asks whether both classes are impossible. Otherwise `float(probabilities[1])` records a plain Python spam probability and `int(probabilities.argmax() == message.label)` adds one for a correct prediction. In `np.logaddexp(*scores)`, the star passes the two class scores as separate arguments. The resulting log normalizer minus the true-class log score is the negative log probability of the true label. The loop appends the ID even for impossible messages, so `len(rows) - impossible` counts exactly the scored messages.

Try a prediction with probabilities `[0.33, 0.67]`. If the true label is spam, the code saves 0.67, adds one correct prediction and about 0.40 loss. With a true ham label, it saves the same probability and adds zero correct predictions and about 1.11 loss. If both scores are impossible, it records a missing probability and counts that message against coverage.

**`diagnostics`** counts training and validation token occurrences with `Counter`, finds a training token with the smallest count, looks up that token's MLE and posterior mean by class, and counts zero MLE cells. It also counts validation occurrences missing from the training vocabulary. The repeated-token and direct-product examples give small comparisons you can reproduce by hand.

**`save_figure`** draws a horizontal bar chart for validation coverage and a second chart for accuracy on the full validation set. It filters the second chart to configurations that answered every message, so both axes in that panel's comparison use the same set of messages.

In `diagnostics()`, `min(training_counts, key=lambda word: (training_counts[word], word))` picks the lowest count, breaking ties alphabetically. `[:, index]` reads its probability in both classes and `.tolist()` converts the result to ordinary lists. Summing `mle.probabilities == 0` across columns counts how many vocabulary entries have MLE probability zero in each class. The unknown-token sum instead counts validation occurrences whose words have no vocabulary column. The underflow example keeps two finite log scores even though both direct products round to zero.

`write_json()` creates the destination parent with `mkdir(parents=True, exist_ok=True)`. `json.dumps(..., indent=2, allow_nan=False)` creates readable JSON and rejects nonstandard numerical values. Python `None` is saved as JSON `null`. In the plot helper, `plt.subplots(1, 2, ...)` creates the two panels, `barh()` draws horizontal bars, `fig.savefig(path)` saves the PNG, and `plt.close(fig)` closes the figure.

## Run and read the results

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_02 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py
```

The first test command finds eight Section 02 tests. The second runs the whole project suite. Each task folder has an `__init__.py` so discovery from `tests/` descends into it. The experiment generates these files:

| File | What to read |
|---|---|
| [02_naive_bayes.json](results/tables/02_naive_bayes.json) | Coverage, accuracy, stable log loss, vocabulary zeros, unknown occurrences, and toy calculations |
| [02_validation_probabilities.json](results/predictions/02_validation_probabilities.json) | Validation message IDs and spam probabilities for each configuration |
| [02_naive_bayes_validation.png](results/figures/02_naive_bayes_validation.png) | One chart with coverage and full-coverage accuracy panels |

## Read the tests

[test_naive_bayes.py](tests/task_02/test_naive_bayes.py) uses a three-message fixture. `setUp()` runs before each test and creates the vocabulary and records. The test class's `fit()` helper constructs a fresh model using that fixture.

| Test | Hand-calculated expectation |
|---|---|
| `test_bernoulli_presence_and_absence` | With only `free` present, ham's joint score multiplies prior `2/3`, absent-call probability `1/4`, present-free probability `2/4`, and absent-win probability `3/4`. The test computes spam's corresponding product and normalizes both. Repeating `free` or passing unknown tokens behaves as expected. |
| `test_multinomial_estimators` | Ham counts `[3, 1, 0]` give the table shown above. The test checks both classes, stronger spam evidence from repeating `win`, and rejection of an invalid interior MAP. |
| `test_impossible_and_unknown_tokens` | With all words unknown, Multinomial has only the prior `[2/3, 1/3]`. MLE gives `win` entirely to spam. The pair `call win` has zero likelihood for both classes in this fixture and must raise the expected exception. |
| `test_integrated_prediction_matches_hand_calculation` | Two first-token draws give `(2/3)(3/4)`. Repeating the test gives the same answer because fitted parameters stay unchanged. A second calculation combines hand-written ham and spam sequence scores with priors. |
| `test_stable_normalization_and_long_message` | Equal very negative logits normalize to `[0.5, 0.5]`. A message with 5,000 repeated tokens still returns finite nonnegative probabilities that sum to one. |

`assert_allclose` allows small floating-point differences. `assert_array_equal` checks exact values. `assertRaisesRegex` checks the exception type and matches part of its message, so it checks the intended failure case.

The model tests call `fit()` and `predict_proba()` directly with a tiny corpus. For example, the MLE test reads the model's fitted word probabilities and compares them with the fractions calculated from the toy token counts. The experiment tests call `evaluate()` and check how it translates predictions and true labels into coverage, accuracy, and loss.

[test_experiment.py](tests/task_02/test_experiment.py) imports the numbered script with `importlib.import_module()`. It trains on one ham message containing `call` and one spam message containing `win`. On three labeled examples, MLE gets `call` right, puts all probability on spam for a ham example containing `win`, and has no class posterior for `call win`. The assertions check all three saved rows, 2 of 3 coverage, 50% accuracy on scored messages, and the `None` value used to represent infinite average loss. A second test uses smoothing so the loss is finite, then checks the average against `(-log(2/3) - log(1/3)) / 2`.

### Optional scikit-learn comparison

Install scikit-learn in the virtual environment if needed. From the repository root in PowerShell, run:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pip install scikit-learn
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --compare-sklearn
```

`action="store_true"` sets the argument to true when you supply the flag. After the usual experiment, `compare_sklearn()` uses the existing training vocabulary to encode the same training and validation messages. Scikit-learn's Bernoulli model binarizes positive counts to presence flags. Its Multinomial models use the raw counts. Reference add-`alpha` smoothing matches our posterior mean. Reference add-`(alpha - 1)` smoothing matches our interior MAP. The benchmark covers these fixed-probability smoothed models. The hand calculations cover raw MLE's impossible messages and the Bayesian sequential update.

For each model, `predict_proba(x_validation)[:, 1]` reads the reference spam probabilities. Subtract the saved probabilities from the matching implementation, take the absolute value, and report the largest difference. Also compare predicted labels and accuracy. The command exits with an error if the probability difference exceeds `1e-10` or any label differs. The verified seed-42 comparison matched all 774 labels for each model. [Saved comparison results](results/tables/02_sklearn_comparison.json)

## Present and defend it

1. **Start with one message.** Say “For `win win free`, Bernoulli records two present features and also uses its absent features. Multinomial counts `win` twice.” Then show a single class log score as log prior plus log likelihood.
2. **Show the chart.** Point first to coverage. Say “Unsmoothed MLE could score 711 of 774 messages. The reported 98.59% accuracy is for those 711. MAP scored all 774 and reached 98.06% accuracy.” Explain that the script shows accuracy in the second panel only for full-coverage configurations. Add that MLE gave the true class zero probability eight times among the scored messages, yielding infinite log loss.
3. **Show the two-token calculation.** Write `(2/3)^2 = 4/9` and `(2/3)(3/4) = 1/2`. Explain the extra count for the second draw. Then show the unit-test run as evidence that the implementation matches the arithmetic.
4. **Rerun with a different prior.** Before running, predict that Bernoulli and MLE stay the same because this option affects only the Dirichlet experiments. Predict stronger smoothing for MAP and posterior mean. Run the command below and compare the JSON tables. In the checked run, MAP validation accuracy moved from 98.06% at alpha 2 to 97.55% at alpha 4. Reserve the test split for later evaluation.

```powershell
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --alpha 4 --output data/rehearsal_nb_alpha4
```

No source edits are needed. `argparse` reads `4` into `args.alpha`, and `main()` passes it to the Multinomial constructors. For ham toy counts `[3,1,0]`, the posterior parameters become `[7,5,4]` instead of `[5,3,2]`. The posterior mean gives the unseen word `4/16 = 0.25` instead of `2/10 = 0.20`. MAP normalizes `[6,4,3]`, and the integrated predictor starts from `[7,5,4]`. The split and vocabulary stay the same. `--output` preserves the default result files and puts the new ones under the Git-ignored data directory.

| Model | Accuracy at alpha 2 → 4 | Mean log loss at alpha 2 → 4 |
|---|---:|---:|
| Multinomial MAP | 98.06% → 97.55% | 0.1241 → 0.1998 |
| Multinomial posterior mean | 97.80% → 97.03% | 0.1618 → 0.2355 |
| Multinomial integrated | 97.80% → 97.03% | 0.1610 → 0.2349 |

All three still score all 774 messages. Bernoulli uses its separate Beta parameter and MLE uses only observed counts, so their results stay the same. Stronger smoothing moved the fitted token probabilities toward a uniform distribution. On this validation set, it increased log loss in all three Bayesian Multinomial configurations.

For your own implementation practice, rebuild the Multinomial count loop first. On the fixture, write the ham counts `[3, 1, 0]` and spam counts `[0, 1, 2]` by hand. Then implement MLE and run `test_multinomial_estimators`. Add smoothing and the integrated update once you can explain each denominator.
