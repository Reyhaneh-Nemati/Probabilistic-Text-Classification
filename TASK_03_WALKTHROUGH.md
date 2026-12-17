# Task 03 walkthrough — Logistic regression from scratch

## What we are trying to learn

Task 01 turned raw SMS messages into clean, reproducibly split records and defined a tokenizer and a training vocabulary. Task 02 used that vocabulary to estimate word probabilities separately for ham and spam. It computed two class scores and normalized them. Task 03 uses the same preprocessing and vocabulary, but learns one weight per token by minimizing prediction loss on the training labels. Validation compares training settings. The held-out test partition is reserved for later.

The bridge from Task 02 is especially simple. If the old model has log scores `a` for ham and `b` for spam, its spam probability is `exp(b)/(exp(a)+exp(b))`. Dividing top and bottom by `exp(b)) gives `1/(1+exp(-(b-a)))`, the sigmoid of the difference. Here we learn that kind of score directly as `z = x @ w + b`, where `b` now means the logistic intercept.

## Source file — `features.py`

The original `tokenize(text)` normalizes case, whitespace, and Unicode using Task 01's `normalize()`, then uses the compiled regular expression to return runs of word characters excluding underscores. `fit_vocabulary(documents)` puts the training tokens into a set, sorts them, then uses `enumerate()` to assign column numbers. Sorting gives repeatable columns.

The new `count_matrix(documents, vocabulary)` makes a two-dimensional array with `np.zeros((number_of_documents, vocabulary_size))`. `enumerate(documents)` gives each token list its row number. For each token, the dictionary membership check tells us whether the token has a column. If it does, `matrix[row, vocabulary[word]] += 1` adds one occurrence. Repeated words increment the same cell. Unknown words have no column.

With vocabulary `{"call": 0, "win": 1}`, the tokens `["win", "win", "unknown"]` become `[0, 2]`. Suppose the weights are `[-0.4, 0.8]` and the bias is `-1`. Then the score is `0*(-0.4) + 2*0.8 - 1 = 0.6`, and the spam probability is about 0.646. The bias is the score for an all-zero row. A positive token weight pushes the score toward spam per occurrence, with other features fixed. [Open features.py](src/sms_spam/features.py)

## Source file — `logistic.py`

### `sigmoid(logits)`

Ordinary sigmoid is `1/(1+exp(-z))`. Directly computing `exp(-z)` can overflow when `z` is very negative. The implemented expression uses the identity `log(sigmoid(z)) = -log(1 + exp(-z))`. NumPy's `logaddexp(0, -z)` evaluates the log sum stably. The final `exp()` gives a probability. `np.asarray(..., dtype=float)` supports scalars and arrays. Examples are `sigmoid(0)=0.5` and `sigmoid(0.6)≈0.646`.

### `binary_cross_entropy(logits, labels)`

For a true spam label, the loss is `-log(p)`. For true ham, it is `-log(1-p)`. From the logit, these are `log(1+exp(-z))` and `log(1+exp(z))`, respectively. `np.where(labels == 1, -logits, logits)` picks the sign for each observation. `np.logaddexp(0, signed_logits)` computes each loss without first rounding the probability. `np.mean()` gives the average. A logit of zero gives loss `log(2)` for either class. A confidently wrong logit of magnitude 1,000 gives loss about 1,000.

### `objective(features, labels, weights, bias, l2)`

`features @ weights` multiplies each feature row by the weight vector and sums its products. Adding the scalar bias adds it to every score. The objective adds `l2 * (weights @ weights) / 2` to mean BCE. The dot product here sums squared weights. The intercept is excluded from the penalty.

**Gaussian prior and MAP.** A zero-mean independent Gaussian prior with variance `sigma²` per weight has negative log prior `sum(w²)/(2*sigma²)` up to a constant. MAP minimizes the sum of training BCE plus this penalty. Dividing the full objective by the number of examples `n` leaves the minimizer unchanged and gives our mean-loss convention with `l2 = 1/(n*sigma²)`. This interpretation explains why higher L2 pushes weights toward zero. We did not place that Gaussian prior on the intercept.

The function returns **one number** that measures how costly the current weights and intercept are on the supplied data. Lower is better for the same data and L2 setting. It computes the value at the parameters you pass in. Training updates the parameters separately using the gradient, and calls `objective()` to record the training curve. The finite-difference check also calls it at nearby parameter values to measure how quickly the objective changes.

For two messages with feature rows `[[1], [0]]`, labels `[1, 0]`, weight `[2]`, bias `0`, and `l2=0.1`:

1. `features @ weights + bias` gives logits `[2, 0]`.
2. The spam message's loss is `-log(sigmoid(2)) ≈ 0.1269`. The ham message's loss is `-log(1 - sigmoid(0)) ≈ 0.6931`. Their mean is about `0.4100`.
3. `weights @ weights` is `2² = 4`, so the penalty is `0.1 * 4 / 2 = 0.2`.
4. The return value is about `0.6100`. Set `l2=0` with the same parameters and it returns about `0.4100`.

L2 regularization charges a cost proportional to the squared Euclidean length of the weight vector. For example, doubling one weight quadruples that weight's penalty. The `/ 2` convention makes the penalty derivative simply `l2 * weight`. The optimizer balances improving the predictions against paying that cost.

### `gradient(features, labels, weights, bias, l2)`

For a single score, the derivative of BCE with respect to the score is `p-y`. The implementation calculates one residual per message. The derivative of `z` with respect to weight `j` is the message's feature value `x_j`. So the derivative for that weight averages `x_j * (p-y)` and adds `l2*w_j` from the penalty. `features.T @ residual` computes all these weighted sums together. The transpose makes the array shape `(features, messages)` so multiplication by the residual vector yields one number per feature. The derivative of `z` with respect to the bias is always 1, so the bias gradient is simply the average residual.

### `hessian(features, weights, bias, l2)`

The Hessian is the matrix of second derivatives. `np.column_stack(...)` appends a column of ones so the intercept behaves like the last weight during this calculation. The derivative of sigmoid is `p*(1-p)`. `curvature[:, None]` reshapes that vector to one multiplier per row, then the code computes `X_aug.T @ (curvature[:, None] * X_aug) / n`. The L2 term adds `l2` to every weight diagonal entry. The final bias diagonal is left alone. For any direction `v`, the data contribution to `v.T @ H @ v` is an average of nonnegative terms `p*(1-p)*(x_aug @ v)**2`. The L2 contribution is also nonnegative. This gives a positive semidefinite Hessian. We build the matrix only for toy data because it grows quadratically with feature count.

### `finite_difference_gradient(..., step=1e-5)`

`np.append(weights, bias)` makes one parameter vector. For each index, copy that vector twice, add a small step to one copy and subtract it from the other. `upper[:-1]` retrieves the weights and `upper[-1]` retrieves the bias. Calculate `(high_loss - low_loss)/(2*step)`. It estimates the derivative using only loss calls, so agreement with the analytical gradient checks its implementation independently.

### The `LogisticRegression` class

| Method | What each part does |
|---|---|
| `__init__()` | Receives and stores the learning rate, number of epochs, L2 strength, batch size, and seed. The checks reject invalid numeric settings. `batch_size=None` selects batch GD. |
| `_update(features, labels)` | Computes `dw` and `db` on those rows. Subtracts `learning_rate * gradient` from each parameter. The underscore marks the method as internal to training. |
| `fit(features, labels)` | Converts inputs to arrays, checks the matrix and aligned binary labels, starts weights and bias at zero, and records the starting objective at epoch 0. `default_rng(seed)` makes shuffle order repeatable. Each epoch does either one full-matrix update or loops over shuffled index slices. `order[start:start + batch_size]` takes the next batch, including any final shorter batch. After each epoch it records the objective over all training rows. `return self` returns the fitted object. |
| `decision_function(features)` | Returns the raw logits `features @ weights + bias`, one score per message. |
| `predict_proba(features)` | Applies sigmoid to the logits and returns one spam probability per message. Ham probability is `1-p`. |

**One update by hand.** In the test fixture, the rows are `[1,0], [0,2], [1,1]`, labels are `[0,1,1]`, and the initial probabilities are all 0.5. The residual is `[0.5,-0.5,-0.5]`. The weight gradient is `[0,-0.5]` and the bias gradient is `-1/6`. At learning rate 0.5, the new weights are `[0,0.25]` and the new bias is `1/12`. Batch GD uses all three examples once. Mini-batch SGD with a batch size of three does the same update. [Open logistic.py](src/sms_spam/logistic.py)

## Experiment — `03_logistic_regression.py`

The imports reuse the Task 01 data pipeline and the new model functions. `matplotlib.use("Agg")` selects a backend that saves images without opening a GUI. `ROOT = Path(__file__).resolve().parents[1]` finds the repository root.

### `main()` in execution order

1. **Parse flags.** `ArgumentParser` reads `--dataset`, `--seed`, `--epochs`, `--rates`, `--batch-size`, `--l2`, and `--output`. The default seed is 42, there are 20 epochs, and the default rates are 0.1, 0.5, and 1.0. `nargs="+"` accepts one or more rates. `parser.error()` gives a readable error for invalid settings.
2. **Prepare the data.** Call the existing loader, duplicate policy, and seeded split. List comprehensions extract training and validation token lists and their labels. The vocabulary is fitted only on train. `count_matrix()` then builds train and validation matrices with the same columns.
3. **Run two loops.** The outer loop chooses batch GD or mini-batch SGD. The inner loop chooses a rate. Each run constructs a fresh model, calls `fit()`, and obtains validation logits.
4. **Record each result.** The dictionary stores optimizer, learning rate, training objective history, validation BCE, and accuracy. `logits > 0` means the spam probability is greater than 0.5. A logit of zero predicts ham. Comparing with the labels gives a Boolean vector, and averaging it gives accuracy. Validation BCE deliberately measures only prediction loss without the training regularization penalty. The `print()` line formats the loss to four decimals and accuracy as a percentage.
5. **Save the evidence.** `sha256(...).hexdigest()` identifies the exact input dataset. The summary records settings, matrix shapes, derivative diagnostics and the six default runs. `mkdir(..., exist_ok=True)` creates output directories. `json.dumps(..., indent=2, allow_nan=False)` serializes the summary and catches any invalid numbers. Finally call `save_loss_plot()`. The `if __name__ == "__main__":` guard runs this orchestration when you execute the file.

### `derivative_check(l2)`

Builds a three-message, two-feature array and chooses nonzero parameters so the regularization terms can be checked. Calls `gradient()` and `finite_difference_gradient()`. Appends the analytical bias derivative to the weight derivatives so the output order matches the numerical vector. `np.max(np.abs(analytic - numerical))` measures the largest discrepancy. `np.linalg.eigvalsh()` returns eigenvalues for the symmetric Hessian. `.tolist()` makes the arrays JSON-ready.

### `save_loss_plot(path, runs)`

`plt.subplots(1, 2, ...)` makes one panel per optimizer. The loop chooses the axis using the optimizer name, and `axis.plot(result["train_objective"], ...)` plots the stored values from epoch 0 onward. The second loop labels both panels and adds legends. `fig.savefig(path)` writes the PNG and `plt.close(fig)` closes it. One epoch is one pass through training. Batch GD gets one update per epoch and mini-batch SGD gets several, so explain the difference before comparing curves by epoch. [Open the experiment](experiments/03_logistic_regression.py)

## Tests — what each function verifies

`setUp()` runs before every test and prepares a small design matrix, labels, weights, and bias. Some tests override these with an even simpler problem. `assert_allclose` compares floating-point arrays within tolerance, `assertAlmostEqual` does the same for scalars, and `assert_array_equal` checks exact values.

| Test method | What you can calculate or predict by hand |
|---|---|
| `test_feature_counts` | `win win oov` produces `[0,2]`, an empty message produces `[0,0]`, and `call` produces `[1,0]`. |
| `test_stable_sigmoid_and_binary_loss` | Extreme logits yield finite limiting probabilities and losses. At zero, loss is `log(2)`. The L2 increment with weights `[0.3,-0.2]` at strength 0.4 is `0.4*(0.09+0.04)/2 = 0.026`. |
| `test_gradient_matches_finite_differences` | Checks each weight and bias derivative against two perturbed objective calls, with and without L2. Each absolute difference must be below `1e-8`. |
| `test_hessian_matches_hand_calculation_and_is_psd` | For rows 0 and 2 at zero parameters, both curvatures are 0.25. With L2 at 0.3 the expected matrix is `[[0.8,0.25],[0.25,0.25]]`. Also checks symmetry and nonnegative eigenvalues within tolerance. |
| `test_trainers_reduce_loss_and_repeat` | On a simple separable dataset, both trainers lower loss and predict the five labels correctly. A rerun with the same seed reproduces the history. Ten epochs plus epoch zero give 11 stored losses. |
| `test_batch_and_full_size_minibatch_match` | Checks the one-step weight and bias calculation above and compares the two optimizers when the batch covers every row. |
| `test_partial_minibatch_is_used` | Three rows at batch size two require two updates. The intercept moves to 0.5 on the first update and then moves again by `1 - sigmoid(0.5)` on the single leftover row. |
| `test_softmax_shift_invariance_and_sigmoid_connection` | Adding 500 to both Task 02 log scores preserves their normalized probabilities. The spam probability also equals sigmoid of the score difference. |

[Open the tests](tests/task_03/test_logistic.py)

## Run it and present it

From the repo root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
..venv\Scripts\python.exe -m unittest discover -s tests/task_03 -v
..venv\Scripts\python.exe experiments/03_logistic_regression.py
```

Open the [learning curves](results/figures/03_learning_curves.png) and the [metrics and derivative diagnostics](results/tables/03_logistic_regression.json). The terminal reports validation loss and accuracy. The report explains the default run and compares handwritten expectations with code outputs. [Open report.md](report.md)

1. **Point to a single feature row.** Show how two occurrences of `win` become a count of 2. Multiply by its weight, add the other features and bias, and apply sigmoid.
2. **Verify one update.** Show the zero-start calculation with the three-message toy fixture. Then run the tests and open the JSON derivative check. Explain how finite differences independently estimate the slope and why we expect nonnegative Hessian eigenvalues.
3. **Explain the curves.** The horizontal axis is epochs and the vertical axis is the same penalized training objective. Expect different rates to change the size of the steps. Point out how many updates each optimizer makes per epoch and use validation BCE to discuss generalization.
4. **Change one setting live.** Run the same data and seed with two rates, then compare curves. This example uses a lower and a higher rate than the defaults, and writes to the ignored data directory:

```powershell
..venv\Scripts\python.exe experiments/03_logistic_regression.py --rates 0.01 2 --output data/rehearsal_logistic_rates
```

Explain that small steps can make progress slowly over a fixed number of epochs. Larger steps can speed up learning or overshoot. For an L2 demo instead, use `--l2 0.01` and keep the learning rates fixed. State ahead of time that stronger L2 penalizes large weights more heavily. Compare validation BCE across the reruns because the training objectives use different penalty strengths.

## Code reading notes

Read this section with the files open. First trace one message through the feature matrix and the model. Then trace one training update and one experiment run.

### `features.py` — Python loops and column numbers

| Expression | What Python does |
|---|---|
| `TOKEN = re.compile(r"[^\W_]+")` | Prepares the regular expression once when the module loads. It matches a run of word characters with underscores excluded. The `r` passes the backslash through to the pattern engine. |
| `TOKEN.findall(normalize(text))` | Cleans the text first. Then returns every matched token in order, including repeats. |
| `words.update(document)` | Adds every token in this document to a set. A set has one entry for each distinct token. |
| `{word: index for index, word in enumerate(sorted(words))}` | Sorts the unique tokens, numbers them from zero, and builds a dictionary from word to number. |
| `np.zeros((len(documents), len(vocabulary)))` | Allocates one row per message and one column per vocabulary word. A zero starts every feature count. |
| `for row, document in enumerate(documents):` | Gives the message's row number and its token list at the same time. |
| `if word in vocabulary:` | Checks the dictionary keys. Only known tokens have a column number. |
| `matrix[row, vocabulary[word]] += 1` | Looks up the column, reads the current cell, adds one, and writes it back. For `win win`, the same cell changes from 0 to 1 to 2. |

### `logistic.py` — Trace each calculation

Use the three-message test fixture to keep track of shapes. `features` is `(3, 2)`, `weights` is `(2,)`, `labels` is `(3,)`, and `bias` is a scalar. The model predicts one logit and one spam probability per row, so each output has shape `(3,)`.

**`sigmoid()`.** `np.asarray(logits, dtype=float)` converts numbers or a list to a NumPy value that supports elementwise operations. Unary `-` changes each sign. `np.logaddexp(0.0, -z)` calculates `log(exp(0) + exp(-z))` stably. For `z=0`, that is `log(2)`. Negating and exponentiating gives `exp(-log(2)) = 0.5`. For an array, those operations happen to every score.

**`binary_cross_entropy()`.** `labels == 1` makes a Boolean mask. `np.where(mask, -logits, logits)` selects the negative score for spam and the original score for ham. For logits `[2, 2]` and labels `[1, 0]`, it produces `[-2, 2]`. Applying `logaddexp(0, signed_logits)` gives about `[0.127, 2.127]`. Both messages were predicted spam. Only the ham message gets the larger loss. `np.mean()` averages the two losses, and `float()` returns a plain Python number.

**`objective()`.** `features @ weights` applies the dot product to each row. Adding the scalar `bias` broadcasts it across all rows. `weights @ weights` is a single number, the sum of squared weights. Add the scaled penalty to the BCE. The validation experiment calls BCE directly because the penalty belongs to the training objective.

**`gradient()`.** Subtract the true labels from the sigmoid probabilities. At initialization, all probabilities are 0.5. For labels `[0, 1, 1]`, the residuals are `[0.5, -0.5, -0.5]`. `features.T` swaps rows and columns. Its first row now contains the three values of feature zero, so its dot product with the residuals gives that feature's total contribution to the gradient. Divide each feature's result by `len(labels)` and add `l2 * weights`. `residual.mean()` gives the separate bias derivative.

**`hessian()`.** `np.ones(len(features))` produces one 1 per message. `np.column_stack()` places it after the feature columns to represent the bias. For the two-feature toy data, the augmented shape is `(3, 3)`. `curvature[:, None]` turns a vector of three sigmoid derivatives into a `(3, 1)` column so each derivative multiplies its entire message row. Multiplying on the left by the augmented transpose gives a square matrix with one row and column per parameter. `result[:-1, :-1]` selects the weight block before the final bias row and column. `np.eye(len(weights))` makes an identity matrix, so adding it times L2 increases only the weight diagonal.

**`finite_difference_gradient()`.** `np.append(weights, bias)` puts the intercept at the last index. `np.zeros_like(parameters)` makes room for one numerical derivative per parameter. Each loop iteration copies the original parameters into `upper` and `lower`. Only the current index changes, by `+step` and `-step`. In each call to `objective()`, `[:-1]` selects the weights and `[-1]` selects the intercept. Divide the difference in the two losses by the distance `2 * step`. The output is ordered like the parameter vector.

**`LogisticRegression.__init__()` and `_update()`.** `self.learning_rate = learning_rate` stores a setting on the object for later use. The constructor also stores epochs, penalty, batch size, and seed. It raises `ValueError` when a setting fails the checks. During training, `dw, db = gradient(...)` unpacks the two derivative results. `self.weights -= self.learning_rate * dw` takes one step against the weight gradient. The bias line does the same for the scalar intercept.

**`LogisticRegression.fit()`.** The input checks expect a matrix and one binary label per row. `np.zeros(features.shape[1])` creates one weight per column. `self.losses = [objective(...)]` records the loss before any update. `for _ in range(self.epochs)` counts training epochs. For batch GD, the update receives the whole matrix. Otherwise, `rng.permutation(len(labels))` gives a shuffled ordering of all row indices. `range(0, len(labels), self.batch_size)` generates batch start positions. If there are five observations and the batch size is two, the starts are 0, 2, and 4. The last slice includes just one index. `features[indices]` and `labels[indices]` take matching rows. Once the epoch ends, `.append(objective(...))` saves the objective for the full training data. `return self` allows `model = LogisticRegression(...).fit(x, y)`.

**`decision_function()` and `predict_proba()`.** The first uses the fitted weights to produce logits. The second calls the first and applies sigmoid. For a fitted logit of `0.6`, the returned spam probability is about `0.646`. At prediction time these routines perform arithmetic with the saved parameters.

### `test_logistic.py` — Follow the test commands

- **`setUp()`** initializes fixture variables on `self`. The test runner calls it before each method whose name begins with `test_`.
- **`test_feature_counts()`** gives `count_matrix()` three short token lists. `assert_array_equal(actual, expected)` compares every entry, including the zero row from an empty message.
- **`test_stable_sigmoid_and_binary_loss()`** calls sigmoid and BCE with scores of magnitude 1,000. It also subtracts the objective without L2 from the objective with L2, so the difference should be exactly the penalty within floating-point tolerance.
- **`test_gradient_matches_finite_differences()`** loops over two penalty values. `np.append(dw, db)` combines the analytical weight and bias gradients in the same order as the numerical result. `rtol=0, atol=1e-8` checks a fixed absolute tolerance for each entry.
- **`test_hessian_matches_hand_calculation_and_is_psd()`** compares the entire 2×2 matrix against its expected entries. `actual.T` checks symmetry. `eigvalsh(actual) >= -1e-12` checks each eigenvalue with a small rounding allowance. `.all()` requires every check to pass.
- **`test_trainers_reduce_loss_and_repeat()`** loops over full-batch and size-two mini-batch training. `losses[-1]` is the final objective and `losses[0]` is the start. `predict_proba(x) > 0.5` converts probabilities into Boolean decisions, which are compared with the binary labels. Fitting a fresh object with the same seed checks repeatability.
- **`test_batch_and_full_size_minibatch_match()`** fits both optimizers for one epoch. With one batch containing all rows, it checks that both weight updates agree and that the bias equals the hand-calculated `1/12`.
- **`test_partial_minibatch_is_used()`** sets all features to zero so only the intercept moves. With three positive labels and size-two batches, the first update gives intercept 0.5 and the second must add `1 - sigmoid(0.5)`.
- **`test_softmax_shift_invariance_and_sigmoid_connection()`** passes the two class scores to Task 02's normalizer. It compares with the probabilities after adding a shared constant, then independently computes the spam probability with sigmoid of the score difference.

### `03_logistic_regression.py` — Read each output line

- **`derivative_check(l2)`** uses fixed nonzero weights and a bias so this check exercises the L2 gradient. `np.abs(analytic - numerical)` calculates one error per parameter. `np.max()` selects the worst. `eigvalsh(curvature)` uses the Hessian's symmetry to find its eigenvalues. The dictionary stores the underlying numbers so you can show more than a pass message.
- **`save_loss_plot(path, runs)`** unpacks each run into optimizer, rate, and result. The `if ... else` expression selects one of the two axes. Matplotlib uses the positions 0, 1, and so on as the epoch numbers when only y-values are passed to `plot()`. `f"rate {rate:g}"` prints a compact number in the legend. `zip(axes, titles)` pairs the axes with their titles. `set()` changes labels, `legend()` displays the line labels, and `savefig()` writes the assembled figure.
- **`main()`** reads arguments and creates the arrays, then fits and evaluates a new object for each optimizer/rate combination. `runs.append((optimizer, rate, result))` keeps the entries in run order for plotting. The summary comprehension `[result for _, _, result in runs]` extracts the dictionaries for JSON. In the console string, `:.4f` prints four decimal places and `:.2%` prints a proportion as a percentage with two decimals. `allow_nan=False` stops a corrupted numeric result from silently becoming a nonstandard JSON value.

### Read the Python statements in order

These are excerpts from the actual functions with explanatory comments added. The comments describe what each statement changes and why it is there.

**`count_matrix()`**

```python
matrix = np.zeros((len(documents), len(vocabulary)))  # One row per message, one column per word.
for row, document in enumerate(documents):            # Get the row number and its list of tokens.
    for word in document:                             # Visit every occurrence, including repeats.
        if word in vocabulary:                        # Check whether this token has a known column.
            matrix[row, vocabulary[word]] += 1         # Look up the column and add one to its count.
return matrix                                         # Give the caller the completed feature matrix.
```

**`sigmoid()`, `binary_cross_entropy()`, and `objective()`**

```python
def sigmoid(logits):
    # Convert to floats, negate the scores, compute stable log(1 + exp(-z)),
    # negate that result, then exponentiate to get one probability per score.
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=float)))

def binary_cross_entropy(logits, labels):
    logits = np.asarray(logits, dtype=float)            # Enable element-by-element arithmetic.
    labels = np.asarray(labels)                        # Enable an element-by-element class check.
    signed_logits = np.where(labels == 1, -logits, logits)  # Pick the loss sign for each true label.
    return float(np.mean(np.logaddexp(0.0, signed_logits)))  # Compute each loss, then average.

def objective(features, labels, weights, bias, l2=0.0):
    logits = features @ weights + bias                  # One score per feature row.
    return binary_cross_entropy(logits, labels) + l2 * (weights @ weights) / 2
    # The second term uses the dot product of weights with themselves as the sum of squares.
```

**`gradient()` and `hessian()`**

```python
def gradient(features, labels, weights, bias, l2=0.0):
    residual = sigmoid(features @ weights + bias) - labels  # One p - y value per message.
    weight_gradient = features.T @ residual / len(labels) + l2 * weights
    # Transpose moves features to the rows. Each row dots with the residual vector.
    # Divide by the message count, then add the penalty derivative for each weight.
    bias_gradient = float(residual.mean())             # Every message's score contains one bias.
    return weight_gradient, bias_gradient              # Keep the vector and scalar separate.

def hessian(features, weights, bias, l2=0.0):
    p = sigmoid(features @ weights + bias)             # Get the current probability for each row.
    augmented = np.column_stack((features, np.ones(len(features))))  # Add an intercept column.
    curvature = p * (1 - p)                            # One second derivative per logit.
    result = augmented.T @ (curvature[:, None] * augmented) / len(features)
    # Turn curvature into a column so each row is scaled by its matching value.
    # Matrix multiplication then adds contributions to every parameter pair.
    result[:-1, :-1] += l2 * np.eye(len(weights))       # Add penalty curvature to the weight diagonal.
    return result                                      # The intercept is the last row and column.
```

**`finite_difference_gradient()`**

```python
parameters = np.append(weights, bias)             # Put the intercept at the end of one vector.
numerical = np.zeros_like(parameters)             # Reserve one result for every parameter.
for index in range(len(parameters)):
    upper = parameters.copy()                     # Make two independent copies of the starting point.
    lower = parameters.copy()
    upper[index] += step                          # Move the chosen parameter up.
    lower[index] -= step                          # Move that same parameter down.
    high = objective(features, labels, upper[:-1], upper[-1], l2)
    low = objective(features, labels, lower[:-1], lower[-1], l2)
    # In each call, [:-1] means all entries before the last and [-1] means the last.
    numerical[index] = (high - low) / (2 * step)   # Change in loss divided by distance moved.
return numerical
```

**Inside `LogisticRegression.fit()` after the input checks**

```python
self.weights = np.zeros(features.shape[1])    # shape[1] counts the columns, so one weight per word.
self.bias = 0.0                               # Start the intercept at zero.
self.losses = [objective(features, labels, self.weights, self.bias, self.l2)]
                                              # Store loss before training. This is epoch zero.
rng = np.random.default_rng(self.seed)         # Create a random generator for repeatable shuffles.
for _ in range(self.epochs):                   # Do the requested number of passes over the data.
    if self.batch_size is None:
        self._update(features, labels)         # One update receives every training row.
    else:
        order = rng.permutation(len(labels))   # Shuffle the indices, keeping original arrays intact.
        for start in range(0, len(labels), self.batch_size):
            indices = order[start:start + self.batch_size]  # Take the next batch of indices.
            self._update(features[indices], labels[indices])  # Use those same rows and labels.
    self.losses.append(objective(features, labels, self.weights, self.bias, self.l2))
                                              # Measure the full training objective after the pass.
return self                                   # Return the object that now holds fitted parameters.
```

Before that block, `np.asarray(..., dtype=float)` converts the inputs and the `if` checks the feature matrix, label shape, and binary values. `_update()` gets two values from `gradient()` using `dw, db = ...`, and the two `-=` lines take steps in the opposite direction. `decision_function()` later uses the saved weights and bias to compute a vector of raw scores. `predict_proba()` transforms that score vector using `sigmoid()`.

**Inside the experiment’s training and evaluation loops**

```python
runs = []  # Store results in the order they are run.
for optimizer, batch_size in (("Batch GD", None), ("Mini-batch SGD", args.batch_size)):
    # Tuple unpacking assigns the display name and batch-size setting together.
    for rate in args.rates:
        model = LogisticRegression(rate, args.epochs, args.l2, batch_size, args.seed)
        # A fresh object keeps each run independent of the previous run's fitted values.
        model.fit(x_train, y_train)               # Learn weights using training data only.
        logits = model.decision_function(x_val)  # Get validation scores without updating weights.
        result = {
            "optimizer": optimizer,
            "learning_rate": rate,
            "train_objective": model.losses,     # Initial objective followed by one value per epoch.
            "validation_log_loss": binary_cross_entropy(logits, y_val),
            "validation_accuracy": float(np.mean((logits > 0) == y_val)),
        }
        # A positive logit predicts spam. Comparing with y_val makes a True/False correctness array.
        # The mean of that array is the fraction correct.
        runs.append((optimizer, rate, result))    # Keep these values together for the chart.
```

**A test assertion in context**

```python
for l2 in (0.0, 0.4):                               # Check unpenalized and penalized derivatives.
    dw, db = gradient(self.x, self.y, self.w, self.b, l2)
    numeric = finite_difference_gradient(self.x, self.y, self.w, self.b, l2)
    np.testing.assert_allclose(np.append(dw, db), numeric, rtol=0, atol=1e-8)
```

The first calculation uses the formula for the gradient and the second uses changes in the loss. `np.append(dw, db)` turns two outputs into the same order used by the numerical function. `assert_allclose` compares corresponding entries and fails if any absolute error exceeds `1e-8`. The descriptions above give the same input → operation → assertion path for the other test methods.

### PowerShell reference

| Command or option | Meaning |
|---|---|
| `$env:PYTHONPATH = (Resolve-Path .\src).Path` | Resolve `src` relative to the repo root, take its full path, and add it as the Python import search path in this PowerShell session. Repeat in each new window. |
| `.\.venv\Scripts\python.exe` | Use the Python executable inside this project's virtual environment. The leading `.\` means start from the current folder. |
| `-m unittest discover -s tests/task_03 -v` | Run Python's `unittest` module, discover tests starting in the Task 03 folder, and print each test name. Use `-s tests` for all tasks. |
| `experiments/03_logistic_regression.py --help` | Run the script's argument parser and list its options. Help exits before training. |
| `experiments/03_logistic_regression.py --rates 0.01 2` | Train both optimizer configurations at exactly the two supplied rates, keeping other settings at their defaults. |
| `--epochs 5` / `--batch-size 64` | The first changes the number of passes for both optimizers. The second changes how many rows SGD uses per update. Batch GD still uses all training rows. |
| `--l2 0.01` | Change the training penalty for both optimizers. The reported validation BCE remains a prediction-only measurement. |
| `--output data/rehearsal_logistic_rates` | Send the generated JSON and PNG to a separate local folder, so the default results in `results/` are available for comparison. |

For a quick live demo, tack `--epochs 5` onto the rehearsal command. Explain that this is a five-epoch comparison and open its JSON to confirm the setting. The default chart and report use 20 epochs.
