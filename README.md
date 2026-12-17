# Probabilistic Text Classification

From-scratch SMS spam classification internship project. The seven experiments cover exploratory analysis, Naive Bayes, logistic regression, probability metrics, calibration, label shift, and paired statistical validation.

## Set up and run

Run these commands from the repository root in PowerShell with Python 3.10 or later. Each project command uses the virtual environment directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The virtual environment holds dependencies. `PYTHONPATH` tells Python to look under `src/` when importing `sms_spam`. Set it again in each new PowerShell window. If `Test-Path .\.venv\Scripts\python.exe` returns `False`, run the environment creation command first.

Download and extract the [UCI SMS Spam Collection ZIP](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) into `data/raw/`. The experiment expects `data/raw/SMSSpamCollection`. The downloaded file's SHA-256 is `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`. Git ignores the entire `data/` directory, including the split manifest.

Run all seven experiments in order after extracting the dataset:

```powershell
Get-ChildItem -LiteralPath experiments -Filter '0?_*.py' | Sort-Object Name | ForEach-Object {
    .\.venv\Scripts\python.exe $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $($_.Name)" }
}
```

By default, the scripts write tables and plots under `results/`. The report records the fixed split, model settings, and measured results. [Experiment report](report.md)

The experiment uses seed 42 by default. It saves the checksum, cleanup counts, class counts, and original line IDs per split to `data/splits/split_seed_42.json`. It writes a summary to [results/tables/01_summary.json](results/tables/01_summary.json) and three plots to [results/figures/](results/figures/). Use `--output` to save a second run's figures and summary separately.

Use `--words call now --output data/rehearsal_call_now` to compare a different pair. The first token is the row and the second is the column. The script generates both presence vectors automatically. Look under `word_pair_dependence.overall.joint` for the custom pair's training joint table. The bottom-right entry is the probability that a training message contains both tokens.

## Learn Section 01

The results guide explains the tables and charts produced by the experiment. [Task 01 results guide](TASK_01_RESULTS_GUIDE.md)

Read [data.py](src/sms_spam/data.py), [features.py](src/sms_spam/features.py), [descriptive.py](src/sms_spam/descriptive.py), and finally [the experiment](experiments/01_data_analysis.py). The experiment handles files and plots. The source modules contain functions the tests can call independently.

1. **Read and clean.** `with path.open(...)` closes the file automatically. `enumerate(..., start=1)` gives each message its original line number. `partition("\t")` splits once so the rest of the line belongs to the message. `Message` is a frozen dataclass holding ID, label, and normalized text. `int(label == "spam")` converts true to 1 and false to 0. Unicode normalization, case folding, and whitespace collapsing make equivalent spellings such as `FREE   offer` and `free offer` share a key.
2. **Remove duplicates, then split.** `defaultdict(list)` makes one bucket per normalized message. A set of labels shows whether a bucket contains both classes. Keep the first same-label copy and discard every row in conflicting groups. `default_rng(seed).permutation(n)` shuffles indices. Slicing each class separately keeps close to 70/15/15 proportions. This order prevents a normalized duplicate from appearing across splits. The vocabulary and descriptive statistics use the training split only.
3. **Turn text into measurements.** `re.compile(r"[^\W_]+")` prepares a pattern for runs of Unicode letters and digits. `findall` returns them in order. `Counter.most_common(15)` ranks repeated occurrences. A `set` instead answers whether a word occurred at least once, which is what the dependence analysis needs. `sorted` and `enumerate` give vocabulary entries stable integer columns. A mask such as `labels == 1` selects spam rows in a NumPy array.
4. **Compute moments.** Give each observation weight `1/n`. Expectation is the average, variance is the average squared deviation, and standard deviation is its square root. Covariance is the average product of the two centered vectors. It is positive when above-average values tend to occur together. This exercise describes the observed training set using denominator `n`.
5. **Convert counts to probabilities.** `zip(x, y)` gives you one pair at a time. Use that pair as the row and column of the count table and increment that cell. For rows `free` and columns `win`, both axes are ordered absent, present. Divide by the total for joint probabilities. `sum(axis=1)` sums across columns for row marginals, and `sum(axis=0)` gives column marginals. Divide each joint row by its marginal for the column distribution given that row. A zero-mass row is undefined and appears as `null` in JSON.
6. **Check independence and information.** `np.outer(px, py)` constructs the joint probabilities expected under independence. Compare them with observed probabilities overall and separately within ham and spam. Entropy is the average surprise `-log2(p)` in bits. Mutual information averages `log2(p(x,y)/(p(x)*p(y)))` over the observed joint distribution. Calculate word/class mutual information with the same table functions by using the spam label as the column variable.

### Work one example by hand

Suppose your four messages have `(free, win)` flags `(0,0), (0,1), (0,1), (1,1)`. The count table is `[[1,2],[0,1]]`. Compute `P(win)=3/4`, `P(free and win)=1/4`, and `P(win | free)=1`. Independence would give `(1/4)*(3/4)=3/16` for the joint event. The difference is `1/16`, also the covariance of the two binary indicators. Now change the last message to `(1,0)` and predict the sign before checking in Python.

Run one test file with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_01 -p test_descriptive.py -v`. The tests cover normalized duplicates, conflicting labels, deterministic disjoint splits, train-only vocabulary, moments, joint and conditional probabilities, undefined conditioning, and known information values. As a follow-up exercise, add a test with all four flag combinations equally frequent and verify zero covariance as well as zero mutual information.

## Learn Section 02

[Walk through the Naive Bayes source, experiment, tests, and presentation](TASK_02_WALKTHROUGH.md). Run Section 02 with `.\.venv\Scripts\python.exe experiments/02_naive_bayes.py`.

For the optional reference comparison, install scikit-learn with `.\.venv\Scripts\python.exe -m pip install scikit-learn`, then add `--compare-sklearn` to the Section 02 command. It writes the [probability and label comparison](results/tables/02_sklearn_comparison.json).

## Learn Section 03

[Walk through the logistic regression source, tests, experiment, and presentation](TASK_03_WALKTHROUGH.md). Run the experiment with `.\.venv\Scripts\python.exe experiments/03_logistic_regression.py`. Run Section 03 tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_03 -v`.

## Learn Section 04

[Start with the evaluation concepts and follow the code line by line](TASK_04_WALKTHROUGH.md). Run the experiment with `.\.venv\Scripts\python.exe experiments/04_evaluation.py` and the tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_04 -v`.

## Learn Section 05

Run the experiment with `.\.venv\Scripts\python.exe experiments/05_calibration_and_cost.py` and the tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_05 -v`. [Calibration, decision costs, and code walkthrough](TASK_05_WALKTHROUGH.md)

## Learn Section 06

Run the experiment with `.\.venv\Scripts\python.exe experiments/06_shift_and_sampling.py` and the tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_06 -v`. [Label shift, sampling, and code walkthrough](TASK_06_WALKTHROUGH.md)

## Learn Section 07

Run the experiment with `.\.venv\Scripts\python.exe experiments/07_paired_validation.py` and the tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests/task_07 -v`. Discovery from `tests/` includes all seven tasks. [Paired inference and code walkthrough](TASK_07_WALKTHROUGH.md)
