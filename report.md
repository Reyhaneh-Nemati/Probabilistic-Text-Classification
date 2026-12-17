# Experiment report

This report covers all seven sections of the supplied *Probabilistic Text Classification from Scratch* internship assignment. The methods draw on Chapters 1, 3–6, 9, 11, and 12 of the supplied *Probability and Statistics* study guide. Run the experiments from the repository root. [UCI SMS Spam Collection](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) · [Setup](README.md)

## 01. Statistical analysis

**Hypothesis.** Spam is a minority. Spam messages tend to be longer, and `free` and `win` each provide information about the class. Mixing classes can change the apparent dependence between these words.

**Theoretical expectation.** Independence requires the joint table to equal the outer product of its marginals. Conditional independence requires that equality separately within each class. The difference for the both-present cell is the covariance of the binary indicators. Word/class mutual information is zero for an exactly independent population table.

**Setup.** Start with 5,574 rows from the UCI SMS Spam Collection archive. The extracted `SMSSpamCollection` file has SHA-256 `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`. Normalize Unicode, case, and whitespace and group by normalized text before splitting. The cleanup removed 415 same-label duplicate rows and found zero conflicting groups. Seed 42 shuffles each class separately and allocates approximately 70%, 15%, and 15% to training, validation, and test. The resulting sizes are 3,611, 774, and 774. All statistics below use training messages.

| Class | Training messages | Mean tokens | Standard deviation |
|---|---:|---:|---:|
| Ham | 3,162 | 14.90 | 12.10 |
| Spam | 449 | 25.26 | 6.18 |

| Group | Messages containing both words | Covariance of presence |
|---|---:|---:|
| Overall | 6 | 0.001314 |
| Ham | 0 | -0.000014 |
| Spam | 6 | -0.001240 |

**Results and interpretation.** Spam is 12.43% of training messages. Word/class mutual information is 0.0523 bits for `free` and 0.0222 bits for `win`. Overall covariance is positive while the class-specific estimates are negative. Both words occur more frequently in spam, which can create positive association when the classes are pooled. Only six training messages contain both words, so the within-class estimates are sensitive to small changes in the sample. These descriptive differences motivate checking Naive Bayes probability quality later.

**NLP application.** Message length and token presence are interpretable screening features. Per-class histograms and contingency tables help identify class imbalance and reveal when a conditional-independence assumption needs empirical scrutiny.

Raw counts, probability tables, vocabulary size, and token frequencies are in [the summary JSON](results/tables/01_summary.json). Plots are in [results/figures/](results/figures/).

### Methods and assignment answers

- **Cleaning and measurements.** Normalize Unicode, case, and whitespace before grouping identical texts. Keep the first same-label copy and discard any group with conflicting labels. After splitting, count token occurrences and measure message lengths separately for ham and spam. The three plots show class counts, the 15 most frequent tokens in each class, and class-normalized length distributions.
- **Expectation, variance, standard deviation, and covariance.** Give each observation weight `1/n`. Expectation is the average, variance is the average squared distance from the mean, and standard deviation is the square root of variance. Covariance averages products of paired deviations from their respective means. For binary indicators it equals `P(X=1,Y=1) - P(X=1)P(Y=1)`.
- **Joint, marginal, and conditional probability.** Build a count table with `free` presence as the row and `win` presence as the column. Divide by the grand total for the joint table, sum rows or columns for marginal probabilities, and divide each joint row by its marginal for `P(win flag | free flag)`. An empty conditioning group gives an undefined conditional.
- **Independence and conditional independence.** The overall count table is `[[3455,30],[120,6]]` in absent/present order. The observed joint presence is `6/3611 ≈ 0.001662`. Independence would predict `(126/3611)(36/3611) ≈ 0.000348`. Within ham the table is `[[3124,4],[34,0]]`. Within spam it is `[[331,26],[86,6]]`. The joint presence rate in spam is `6/449`, compared with `(92/449)(32/449)` under within-spam independence. The joint tables deviate from exact empirical factorization. Sparse co-occurrences limit what we can conclude about population independence.
- **Entropy and mutual information.** Entropy averages `-log2(p)` under the observed distribution. Class entropy is 0.54172 bits. Presence entropy is 0.21837 bits for `free` and 0.08059 bits for `win`. Word/class mutual information averages `log2(P(word flag, label)/(P(word flag)P(label)))` over the joint table. The values in this run were 0.05231 and 0.02224 bits respectively.

### Theory compared with the code

Use the four paired observations `(0,0), (0,1), (0,1), (1,1)`. The hand calculation puts two observations in the top-right cell. One of four contains both words, and the sole `free` observation contains `win`.

| Quantity | Hand calculation | Code result |
|---|---|---|
| Count table | `[[1,2],[0,1]]` | `[[1,2],[0,1]]` |
| Joint table | `[[1/4,2/4],[0,1/4]]` | `[[0.25,0.50],[0.00,0.25]]` |
| Marginals for X and Y | `[3/4,1/4]` and `[1/4,3/4]` | `[0.75,0.25]` and `[0.25,0.75]` |
| Conditional rows | `[[1/3,2/3],[0,1]]` | `[[0.333333,0.666667],[0,1]]` |
| Covariance of flags | `1/4 - (1/4)(3/4) = 1/16` | `0.0625` |
| Moments of `[1,3]` | Mean 2, variance 1, standard deviation 1 | `2.0, 1.0, 1.0` |
| Information checks | Independent balanced flags give 0 bits. Identical balanced flags give 1 bit. | `0.0` and `1.0` |

The Task 01 suite also passes checks for constant variance, undefined conditioning, invalid all-zero tables, reproducible disjoint splits, normalized duplicates and conflicting labels, and a vocabulary that excludes held-out-only words. [Task 01 tests](tests/task_01/)

## 02. Naive Bayes

**Hypothesis.** Smoothing will prevent zero probabilities for vocabulary terms missing from one class. Compared with a fixed posterior mean, integrated prediction will change the evidence for repeated tokens.

**Setup.** Use the Section 01 cleaning policy and seed-42 split. Fit the vocabulary and model parameters on 3,611 training messages. Compare predictions on all 774 validation messages. Bernoulli uses Beta(1,1) smoothing for each word/class pair. Multinomial MAP, posterior mean, and integrated prediction use a symmetric Dirichlet with parameter 2 per word. The test split is reserved for later evaluation.

| Model | Scored / 774 | Accuracy on scored messages | Mean log loss on scored messages |
|---|---:|---:|---:|
| Bernoulli | 774 | 97.29% | 0.3158 |
| Multinomial MLE | 711 | 98.59% | Infinite |
| Multinomial MAP | 774 | 98.06% | 0.1241 |
| Multinomial posterior mean | 774 | 97.80% | 0.1618 |
| Multinomial integrated | 774 | 97.80% | 0.1610 |

**Interpretation.** MLE gives both classes zero likelihood on 63 messages, and gives the true class zero likelihood on eight of the messages it can score. Its accuracy describes a smaller subset and its scored-subset log loss is infinite. MAP had the lowest validation loss among the full-coverage configurations in this run. The two Bayesian predictive approaches have equal aggregate accuracy here, and their log losses differ slightly. These are exploratory validation results. The ranking can depend on feature assumptions and prior strength.

**Diagnostic examples.** The training vocabulary has 7,264 words. MLE assigns probability zero to 1,527 vocabulary entries in ham and 4,842 in spam. There are 862 out-of-vocabulary token occurrences among 12,139 validation tokens. In the repeated-token example with posterior parameters (2,1), the plug-in probability is 4/9 and the integrated probability is 1/2. For a long sequence, the direct products of 500 factors of 0.01 or 0.02 both round to zero while their log scores remain finite and distinct.

**NLP application.** Vocabulary smoothing supports inference on class-rare tokens, and log-space arithmetic supports inference on long inputs. Track out-of-vocabulary rates when deploying a vocabulary-based text model.

See the [comparison chart](results/figures/02_naive_bayes_validation.png), [summary](results/tables/02_naive_bayes.json), and [per-message scores](results/predictions/02_validation_probabilities.json).

### Methods and assignment answers

**Bernoulli presence and absence.** For each class and word, count the training messages containing the word. With Beta(1,1), a word present in `d` of `N` class messages has fitted presence probability `(d+1)/(N+2)`. Its absence probability is the complement. The scorer loops over every vocabulary column and explicitly adds its log presence probability if the word appeared, or its log absence probability otherwise. The class log prior is added once. This implements the conditional-independence assumption over yes/no features for each class.

**Multinomial estimates and the Dirichlet update.** For a fixed class, the unknown word distribution is a vector of nonnegative probabilities that sum to one. The Dirichlet prior describes uncertainty over this vector. The categorical likelihood for token counts contributes a factor proportional to the product of `p_i ^ count_i`. The prior density contributes a product of `p_i ^ (alpha_i - 1)`. Multiplying them adds the exponents and yields posterior parameters `alpha_i + count_i`.

For `[call, free, win]`, suppose the ham tokens are `call call call free`. The observed counts are `[3,1,0]`. Starting with `Dirichlet(2,2,2)` gives new parameters `[2+3,2+1,2+0] = [5,3,2]`. These are posterior parameters. Normalizing them produces a probability vector.

| Multinomial estimator | How it turns counts into probabilities | Ham toy example |
|---|---|---|
| MLE | Normalize raw counts, with class token total as the denominator | `[3,1,0]/4` |
| Posterior mean | Normalize posterior parameters `alpha + counts` | `[5,3,2]/10` |
| Interior MAP | Normalize posterior parameters minus one | `[4,2,1]/7` |

The mean is the average probability vector under the posterior. MAP is where its density peaks. The interior MAP formula requires every posterior parameter to exceed 1. With `alpha=1` and a zero class count, at least one posterior parameter equals 1, so the positive interior formula does not apply. If a posterior parameter is below 1, the density can grow without bound as its probability approaches zero. The code checks the interior condition and raises an explicit error. The experiment uses `alpha=2` so all fitted class/word combinations meet it.

**Smoothing and underflow.** Smoothing gives some probability to vocabulary outcomes with small or zero class counts. It increases the numerator for an unobserved class token and increases the denominator for every token in that class. In the toy example raw MLE gives `win` zero probability in ham, the posterior mean gives `2/10`, and MAP gives `1/7`. The real diagnostic finds a token seen once globally. Its MLE probability in spam is 0 and its posterior-mean probability is about 0.0000773. Tokens outside the training vocabulary are skipped and counted in the diagnostics. Log arithmetic addresses a separate numerical issue. Multiplying 500 positive probabilities can round the result to zero. Adding their logs preserves finite scores of about -2302.5851 and -1956.0115 for the reported examples. A truly zero MLE probability still has log probability `-inf`.

**Integrated prediction.** For a sequence, use the class's current posterior mean for the first token, increment that observed token's temporary parameter, then repeat. Under parameters `[2,1]`, the first token repeated twice has probability `(2/3)(3/4) = 1/2`. Holding the posterior mean fixed instead gives `(2/3)^2 = 4/9`. The temporary updates reset for the next document. Both models compute one log score per class, then normalize the prior-weighted likelihoods across ham and spam.

### Theory compared with the code

The tests train on ham `call call`, ham `call free`, and spam `free win win`. The priors are `[2/3,1/3]`. In the vocabulary order above, the Multinomial count rows are `[3,1,0]` and `[0,1,2]`.

| Check | Hand calculation | Code result |
|---|---|---|
| Bernoulli scores for `free` | Ham `(2/3)(1/4)(2/4)(3/4)=1/16`. Spam `(1/3)(2/3)(2/3)(1/3)=4/81`. Normalize to `[81/145,64/145]`. | `[0.55862069,0.44137931]` |
| Multinomial MLE | Normalize each raw count row | `[3/4,1/4,0]` and `[0,1/3,2/3]` |
| Multinomial MAP at alpha 2 | Normalize counts plus one | `[4/7,2/7,1/7]` and `[1/6,2/6,3/6]` |
| Multinomial posterior mean at alpha 2 | Normalize counts plus two | `[5/10,3/10,2/10]` and `[2/9,3/9,4/9]` |
| Integrated two-token likelihood | `(2/3)(3/4) = 0.5` | `0.49999999999999994` |
| Integrated spam posterior for `win win` | Normalize ham `(2/3)(2/10)(3/11)` and spam `(1/3)(4/9)(5/10)`. Spam is `55/82`. | `0.67073171` |
| Stable normalization | Equal log scores correspond to equal class probabilities | `[-10000,-10000]` becomes `[0.5,0.5]` |

The suite also confirms that repeating a word leaves Bernoulli evidence unchanged, Multinomial repetition can strengthen evidence, an all-unknown Multinomial input falls back to the class prior, an all-impossible input raises an error, the integrated predictor preserves the original parameters, and a 5,000-token message yields finite normalized class probabilities. [Task 02 tests](tests/task_02/test_naive_bayes.py)

### Verification commands

From the repository root in PowerShell, with the environment set up according to the README:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe experiments/01_data_analysis.py
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py
```

All 12 tests passed and both experiments completed. Bernoulli's explicit vocabulary loop produced the same validation coverage and accuracy as the previous scoring formula. The numerical log loss agrees to the reported precision.

### Additional verification

Tokenizer tests document that digits are kept, apostrophes split tokens, and empty or punctuation-only inputs yield no tokens. Task 02's experiment tests verify a finite mean log loss by hand and check the coverage and accuracy denominators when some predictions are impossible. In the zero-likelihood fixture, the evaluator scores two of three messages and gets one right. The scored mistake gives the true class probability zero, so the loss is infinite and stored as JSON `null`.

The optional `--compare-sklearn` run fits reference models on the same features and compares spam probabilities for all 774 validation messages. Bernoulli with Beta(1,1) and Multinomial interior MAP and posterior mean with Dirichlet parameter 2 each had zero label disagreements. The largest absolute probability difference across all comparisons was about `3.00e-12`, within the specified `1e-10` tolerance. A separate regression test checks that tiny positive Bernoulli smoothing preserves a finite absence log probability even when the fitted presence probability rounds to one. [Reference comparison JSON](results/tables/02_sklearn_comparison.json)

## 03. Logistic regression

**Assignment goal.** Build a binary text classifier directly in NumPy and show how it learns. This section requires a stable sigmoid and binary cross-entropy, analytical gradient and Hessian, batch gradient descent and mini-batch SGD, a finite-difference gradient check, and inspection of Hessian eigenvalues on a small problem. It also asks us to explain the link between L2 regularization and Gaussian-prior MAP and to plot loss for several learning rates. We use the word counts prepared from the same preprocessing and vocabulary as the earlier tasks.

**Hypothesis.** Logistic regression can learn predictive token weights by lowering binary cross-entropy. Learning rate affects convergence, and mini-batches allow several updates per epoch.

**Setup and theory.** Reuse the seed-42 split and train-only vocabulary. Each of the 7,264 columns is a raw token count. The model calculates `z = X @ w + b` and applies stable sigmoid to obtain the spam probability. Training minimizes mean logit-based BCE plus `lambda * ||w||² / 2`. A zero-mean isotropic Gaussian prior on the weights gives a MAP interpretation with `lambda = 1/(n*sigma²)` under this mean-loss convention. The intercept is unpenalized. The analytical gradient uses the residual `p-y`. The Hessian weights each augmented feature outer product by `p(1-p)` and adds the L2 curvature to the weight block. These terms are positive semidefinite.

### Computation from features to an update

1. **Compute scores.** Multiply each message's count vector by the current token weights and add the bias. For a one-word vocabulary and the two rows `[[1], [0]]`, weight `[2]` and bias zero give logits `[2, 0]`.
2. **Measure prediction error.** With labels `[1, 0]`, the spam probabilities are about `[0.8808, 0.5]`. The assigned probabilities of the correct labels are therefore `[0.8808, 0.5]`. The negative logs are about `[0.1269, 0.6931]`, giving mean BCE `0.4100`. The implementation calculates the same loss directly from logits using `logaddexp` to avoid unstable arithmetic when a probability rounds to zero or one.
3. **Add L2 and return the training objective.** L2 costs `lambda * sum(w²) / 2`, so at `lambda=0.1` the example pays `0.1 * 2² / 2 = 0.2`. The objective returns a single value of about `0.6100`. Larger weights pay a larger cost, and the intercept contributes no penalty. This value is used to monitor training and to compute the numerical gradient. Validation reports BCE alone to measure prediction quality across settings.
4. **Compute the direction of change.** The residuals are about `[-0.1192, 0.5]`. Their mean gives the bias gradient, about `0.1904`. Multiplying by the feature counts and averaging gives the data contribution to the weight gradient, about `-0.0596`. The L2 contribution is `0.1 * 2 = 0.2`, so the full weight gradient is about `0.1404`.
5. **Take an update.** Subtract the learning rate times the gradient from each parameter. At rate `0.5`, this batch moves the weight from `2` to about `1.9298` and the bias from `0` to about `-0.0952`. Batch GD calculates one update using the entire training set. Mini-batch SGD repeats the same calculation on shuffled subsets.
6. **Check derivatives independently.** Perturb one parameter in both directions and divide the difference in objectives by twice the step size. Compare that estimate to the analytical gradient. The Hessian captures second derivatives, and the experiment checks its eigenvalues on a small matrix where the curvature can be inspected.

**Optimizer comparison.** Start from zero parameters in every run. Compare 20 epochs at the rates below, with L2 set to 0.001 and a mini-batch size of 128. Compare the same 774 validation records using unpenalized BCE and accuracy.

| Optimizer | Rate | Final training objective | Validation BCE | Validation accuracy |
|---|---:|---:|---:|---:|
| Batch GD | 0.1 | 0.4262 | 0.4310 | 87.47% |
| Batch GD | 0.5 | 0.2676 | 0.2703 | 90.31% |
| Batch GD | 1.0 | 0.2003 | 0.2036 | 94.06% |
| Mini-batch SGD | 0.1 | 0.1279 | 0.1335 | 96.12% |
| Mini-batch SGD | 0.5 | 0.0792 | 0.0857 | 97.42% |
| Mini-batch SGD | 1.0 | 0.0728 | 0.0788 | 97.55% |

**Interpretation.** The rate-1 mini-batch run had the lowest validation BCE in this comparison. With 3,611 training rows, mini-batch SGD makes 29 updates per epoch and batch GD makes one. The plotted comparison holds data passes fixed. Optimizer conclusions can change with the update budget and rate range. The test set was held back.

### Theory compared with the code

| Check | Expected from theory | Verified result |
|---|---|---|
| Gradient on a two-feature toy problem | Central finite differences should agree for both weights and the intercept | Maximum absolute error `3.82e-12` in the experiment; tests checked with and without L2 |
| Hessian curvature | The matrix is symmetric with nonnegative eigenvalues up to rounding | Experiment eigenvalues approximately `[0.005428, 0.169690, 0.642003]` |
| Hand-computed Hessian | Rows `[0]` and `[2]` at zero parameters with L2 0.3 give `[[0.8,0.25],[0.25,0.25]]` | Matched element by element |
| First GD update | Residuals `[0.5,-0.5,-0.5]` give new weights `[0,0.25]` and bias `1/12` at rate 0.5 | Matched batch GD and a single full-size mini-batch |
| Stable probabilities and loss | Sigmoid approaches 0 or 1 for extreme logits. Confident wrong logits of magnitude 1,000 give BCE about 1,000. | Matched without overflow |

All eight Task 03 tests passed. They also cover count features, the final partial mini-batch, seeded repeatability, learning on separable examples, and softmax shift invariance.

**NLP application.** Logistic regression provides an interpretable linear classifier whose weights represent each token's contribution to spam log-odds. Its raw logits also support later probability evaluation and calibration. [Learning curves](results/figures/03_learning_curves.png) · [Raw metrics and diagnostics](results/tables/03_logistic_regression.json) · [Walkthrough and commands](TASK_03_WALKTHROUGH.md)

## 04. Evaluation and information theory

**Hypothesis.** Models that see the text will improve log loss over a constant training-class prior. Different models can rank differently under threshold-based and probability-based metrics.

**Setup.** Use the seed-42 split. Fit the vocabulary and model parameters on 3,611 training messages. Use the existing Bernoulli settings and the default experiments' lowest-validation-log-loss Multinomial and logistic settings. Each forecast is evaluated on the same 774 test messages, including 96 spam messages. The baseline uses the training spam prior of 0.124342 for every message. The decision threshold is strictly above 0.5 for spam and the ECE uses ten equal-width bins.

| Model | Accuracy | Precision | Recall | F1 | BCE | Brier | ECE | BCE reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Class prior | 87.60% | 0.0000 | 0.0000 | 0.0000 | 0.3749 | 0.1086 | 0.0003 | 0.0000 |
| Bernoulli NB | 97.55% | 1.0000 | 0.8021 | 0.8902 | 0.2586 | 0.0239 | 0.0250 | 0.1162 |
| Multinomial MAP | 98.45% | 0.9667 | 0.9063 | 0.9355 | 0.1546 | 0.0133 | 0.0127 | 0.2202 |
| Logistic regression | 98.19% | 0.9881 | 0.8646 | 0.9222 | 0.0686 | 0.0157 | 0.0194 | 0.3063 |

**Interpretation.** Multinomial MAP catches 87 of 96 spam messages and flags three ham messages. Logistic regression catches 83 and flags one ham. Logistic regression has the lowest log loss, which reflects probabilities assigned to the true labels, while MAP has the highest F1 and lowest Brier in this comparison. The constant baseline has the smallest ECE because its sole forecast nearly matches the test spam rate. Its F1 of zero and larger log loss show why we report the metrics together.

**Information example.** Two equally likely contexts have known spam probabilities 0.25 and 0.75. The unconditional distribution is balanced, with entropy 0.693147 nats. The true conditional entropy is 0.562335, so mutual information is 0.130812. A model forecasting spam at 0.40 and 0.60 has expected cross-entropy 0.612192. Its loss reduction from the true marginal is 0.080955. Its mean conditional KL is 0.049857, the difference between its expected cross-entropy and conditional entropy. The SMS loss improvements use a fitted baseline and a single observed label per message. The conditional KL demonstration uses known distributions supplied by construction.

**Hand checks.** All six Task 04 tests passed. The confusion fixture gives `TP=1, FP=2, TN=1, FN=1`, so accuracy and F1 both equal `2/5`. For labels `[0,1]` and forecasts `[0.25,0.75]`, mean log loss equals `-log(0.75)` and the Brier score equals 0.0625. The ECE fixture gives `(2/3)*0.375 + (1/3)*1 = 7/12`. The KL checks cover identical distributions, a known positive value, and zero support in the forecast.

**NLP application.** Precision and recall show the trade-off between blocking ham and catching spam. BCE, Brier, and ECE describe probability quality for later threshold and calibration analysis. [Results JSON](results/tables/04_evaluation.json) · [Walkthrough](TASK_04_WALKTHROUGH.md)

## 05. Calibration and decision theory

**Hypothesis.** A temperature fitted on validation may improve test probability scores. A higher spam threshold should flag fewer legitimate messages and miss more spam.

**Method.** Retrain the Task 03 selected logistic configuration on the original seed-42 training split. Fit one positive temperature by minimizing logit-based BCE on the 774 validation messages, searching a fixed logarithmic grid that includes 1. This scales logits as `z/T`. Larger positive scores produce higher spam probabilities. On the 774 test messages, compare ten-bin reliability diagrams and probability metrics before and after scaling. The reliability curve plots average probability against the observed spam rate for every occupied bin.

**Calibration results.** The grid selected `T=0.8409`, which moved probabilities away from 0.5. Validation BCE moved from 0.0788 to 0.0764.

| Test metric | Original | Temperature scaled |
|---|---:|---:|
| Log loss | 0.0686 | 0.0644 |
| Brier score | 0.0157 | 0.0153 |
| ECE | 0.0194 | 0.0104 |

**Decision rule.** If the spam probability is `p`, marking spam has expected cost `10*(1-p)` and letting a message through has expected cost `2*p`. Flag spam above `10/(10+2)=5/6`. At equality the two decisions have equal expected cost, and the code chooses ham. The experiment sweeps thresholds and calculates `10*FP + 2*FN`, divided by 774 for the plotted mean.

| Forecasts | Cutoff | False positives | False negatives | Total cost | Cost per SMS |
|---|---:|---:|---:|---:|---:|
| Original | 0.5 | 1 | 13 | 36 | 0.0465 |
| Temperature scaled | 0.5 | 1 | 13 | 36 | 0.0465 |
| Original | 5/6 | 0 | 28 | 56 | 0.0724 |
| Temperature scaled | 5/6 | 0 | 25 | 50 | 0.0646 |

**Interpretation.** The cutoff of 5/6 eliminates the observed false positive and yields more missed spam in this sample. Its three fewer missed spam messages after scaling account for the six-unit cost reduction at that threshold. The 0.5 rule had lower observed cost. The Bayes result describes expected cost with accurate conditional probabilities, while the measured curve reflects fitted probabilities and a finite sample. No threshold was selected from that curve.

**Checks and application.** Four direct tests verify temperature identity and order, a known optimum, reliability-bin coordinates and ECE, and the cutoff and costs on three hand-calculated messages. The SMS example shows how calibration and the relative cost of mistakes both affect the policy for blocking legitimate texts. [Reliability diagram](results/figures/05_reliability.png) · [Cost curve](results/figures/05_threshold_cost.png) · [Results and bin counts](results/tables/05_calibration_and_cost.json) · [Walkthrough](TASK_05_WALKTHROUGH.md)

## 06. Label shift, importance sampling, and ensemble uncertainty

**Hypotheses.** Replacing the class prior should improve predictions under label shift when the source probabilities are accurate. Importance weighting should recover the target mean in expectation when the proposal covers the target. Large weights should increase variance in this SMS experiment. For a fixed message, the variance of a binary outcome from a uniformly chosen classifier should equal the within-model and between-model variance contributions added together.

**Label-shift simulation.** Reuse the seed-42 split and the Task 05 logistic settings. Retrain on the original training split and refit the temperature on validation. The source spam prior is 12.43%. For each target prior, draw 10,000 observations by choosing a class at the specified prevalence and sampling with replacement from its fixed held-out pool. Apply the Bayes correction by adding target prior log-odds and subtracting source prior log-odds. Compare both forecasts on the same sampled messages. Cost is mean cost per message at the Task 05 cutoff of 5/6.

| Target spam | Log loss, original → corrected | Brier | ECE | Mean cost |
|---|---:|---:|---:|---:|
| 5% | 0.0355 → 0.0371 | 0.0077 → 0.0087 | 0.0093 → 0.0069 | 0.0266 → 0.0384 |
| 12.43% | 0.0671 → 0.0671 | 0.0154 → 0.0154 | 0.0116 → 0.0116 | 0.0630 → 0.0630 |
| 30% | 0.1346 → 0.1050 | 0.0344 → 0.0271 | 0.0419 → 0.0162 | 0.1508 → 0.0992 |
| 50% | 0.2100 → 0.1230 | 0.0552 → 0.0337 | 0.0790 → 0.0225 | 0.2562 → 0.1290 |

Correction helps across all measured scores at 30% and 50%, while at 5% it improves ECE and raises the other measured scores. Bayes' formula applies to the true source probabilities under label shift. The fitted probabilities are estimates and the reported measures use finite resamples. The original source prior is a control with a zero correction.

**Importance sampling.** Freeze the calibrated source predictions so every trial estimates the same loss function. Held-out class means are 0.01505 for ham and 0.41315 for spam. Their 50/50 average gives exact target loss 0.21410 on the fixed pools. For each proposal and sample size, take 1,000 repeated draws. The raw mean estimates the proposal expectation. The weighted mean uses `P(class)/Q(class)` for each message's loss and divides by sample size.

| Proposal spam | Samples per trial | Raw bias | Raw variance | Weighted bias | Weighted variance |
|---|---:|---:|---:|---:|---:|
| 50% | 100 | -0.0007 | 0.005257 | -0.0007 | 0.005257 |
| 50% | 1,000 | -0.0000 | 0.000552 | -0.0000 | 0.000552 |
| 10% | 100 | -0.1608 | 0.001166 | -0.0065 | 0.028378 |
| 10% | 1,000 | -0.1591 | 0.000124 | 0.0005 | 0.003034 |
| 2% | 100 | -0.1906 | 0.000295 | 0.0087 | 0.162296 |
| 2% | 1,000 | -0.1911 | 0.000027 | 0.0002 | 0.014571 |

The 50% proposal has unit weights. At 2%, spam receives weight 25, which makes the estimate sensitive to individual spam losses. More draws reduce the observed variance. Small empirical weighted biases are deviations over the 1,000 repetitions. A proposal with zero spam probability cannot cover a target with positive spam probability. In the toy check, class losses 1 and 3 give target mean 2, and the covered ham contribution is 0.5. The weighting helper rejects that proposal explicitly.

**Ensemble.** For one validation message selected by proximity to a zero logistic score, Bernoulli, Multinomial MAP, and calibrated logistic regression forecast approximately 0.99975, 0.99999, and 0.49192. Uniformly choosing a model gives marginal spam probability 0.83055 and binary variance 0.14073. The average within-model variance is 0.08340 and the between-model variance is 0.05734. The sum agrees with the direct calculation. Across 100,000 simulations, the mean is 0.82911 and variance is 0.14169.

**Hand checks and application.** Six tests cover equal priors, prior-odds arithmetic, the class sampler, exact importance estimates and missing support, and total variance. When spam prevalence changes in deployment, posterior correction can adapt decisions under a label-shift assumption. The sampling results quantify how scarce observations of a costly class can make estimated deployment loss volatile. [Results JSON](results/tables/06_shift_and_sampling.json) · [Experiment plot](results/figures/06_shift_and_sampling.png) · [Walkthrough](TASK_06_WALKTHROUGH.md)

## 07. Paired statistical validation

**Hypothesis and setup.** The accuracy difference between classifiers may be small relative to uncertainty from the finite test set. Refit the fixed Task 04 model configurations and evaluate all three pairwise differences on the same 774 test messages at the 0.5 cutoff. Align labels and predictions by original message ID. Accuracy is the primary endpoint, and F1 is descriptive. All differences use first model minus second model.

**Intervals and exact test.** Each message contributes +1, 0, or −1 to the accuracy difference. The CLT interval uses the mean paired difference and sample standard error. The percentile bootstrap resamples both predictions and their shared label together 10,000 times and recomputes F1 in each replicate. Exact McNemar uses the two discordant counts and doubles the smaller fair-binomial tail. The three comparisons use Bonferroni at family alpha 0.05, giving a per-test level of 0.01667. The confidence intervals are individual 95% intervals.

| First vs second | Accuracy difference (pp) | Paired CLT 95% (pp) | Paired bootstrap 95% (pp) | First-only / second-only correct | Exact p | Adjusted p |
|---|---:|---|---|---:|---:|---:|
| Logistic vs MAP | −0.26 | [−1.21, 0.69] | [−1.16, 0.65] | 6 / 8 | 0.7905 | 1.0000 |
| Logistic vs Bernoulli | +0.65 | [−0.02, 1.31] | [0.00, 1.29] | 6 / 1 | 0.1250 | 0.3750 |
| MAP vs Bernoulli | +0.90 | [−0.01, 1.82] | [0.00, 1.81] | 10 / 3 | 0.0923 | 0.2769 |

| First vs second | F1 difference | Paired bootstrap 95% | Group-bootstrap 95%, accuracy (pp) |
|---|---:|---|---|
| Logistic vs MAP | −0.0133 | [−0.0550, 0.0275] | [−1.17, 0.65] |
| Logistic vs Bernoulli | +0.0320 | [0.0024, 0.0665] | [0.00, 1.30] |
| MAP vs Bernoulli | +0.0453 | [0.0066, 0.0891] | [0.00, 1.81] |

**Dependence check.** The test partition has zero exact normalized duplicates. Requiring at least four distinct tokens per message and token-set Jaccard similarity of at least 0.8 detects five linked pairs and gives 769 groups. Resampling those groups as units changes the interval endpoints only slightly. Bootstrap and exact message-level inference assume independent units. Similar templates can correlate errors, and this heuristic groups messages using observable text overlap. The original source groups are unknown.

**Cross-partition sensitivity.** The same heuristic finds 25 test messages with a training match and eight with a validation match. In total, 29 test messages match at least one development message. The other 745 messages give accuracy differences of −0.27 percentage points for Logistic vs MAP, +0.67 for Logistic vs Bernoulli, and +0.94 for MAP vs Bernoulli. The corresponding full-test differences are −0.26, +0.65, and +0.90. This sensitivity check quantifies overlap under the chosen token-set rule. Future messages from independent senders or collection periods could present different templates.

**Actual size and power.** For the observed discordant counts, sum the null probabilities over the exact rejection region to obtain actual Type I error. Under a hypothetical first-model win probability of 0.75 conditional on discordance, summing over the same region gives power. Type II error is one minus that sum.

| First vs second | Discordances | Actual Type I error | Type II error | Power |
|---|---:|---:|---:|---:|
| Logistic vs MAP | 14 | 0.0129 | 0.7189 | 0.2811 |
| Logistic vs Bernoulli | 7 | 0.0156 | 0.8665 | 0.1335 |
| MAP vs Bernoulli | 13 | 0.0034 | 0.8733 | 0.1267 |

**Practical interpretation.** No accuracy comparison reaches the adjusted significance threshold. Few discordances limit precision and power. Logistic and MAP have similar observed accuracy and different error costs. Logistic blocked one legitimate message and missed 13 spam messages, while MAP blocked three legitimate messages and missed nine spam messages. Under the Task 05 costs this gives total costs 36 and 48 respectively at this cutoff. These costs describe the observed decisions. The exact test in this section evaluates accuracy.

**Hand checks.** Nine tests cover ID alignment, a CLT interval with known standard error, zero-width intervals for identical predictions, grouped resampling, McNemar symmetry, exact enumeration, rejection-region calculations, rejection of mismatched inputs, and cross-partition template detection. With six discordances at alpha 0.05, rejection needs all six wins in one direction. The test verifies size `2/64` and power `0.75**6 + 0.25**6`. [Results](results/tables/07_paired_validation.json) · [Interval plot](results/figures/07_paired_accuracy.png) · [Walkthrough](TASK_07_WALKTHROUGH.md)
