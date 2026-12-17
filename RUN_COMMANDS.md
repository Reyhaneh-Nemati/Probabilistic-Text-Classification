# Running the project: tests and experiments

This guide is for **Windows PowerShell** and the current project scripts. Run commands from the `Probabilistic-Text-Classification` directory. Experiments fit models and can take time; task 7 also performs 10,000 bootstrap repetitions and template comparisons.

## 1. Set up

In PowerShell, open the repository directory. Adjust the path if you moved it:

```powershell
Set-Location 'C:\Users\Notebook\Desktop\kntu\sem7\work\ptoject 1\Probabilistic-Text-Classification'
```

Create the environment and install the project dependencies if needed (Python 3.10 or later):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In **each new PowerShell window**, make the `src` package importable:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
```

Check the environment and the data file:

```powershell
Test-Path .\.venv\Scripts\python.exe
Test-Path .\data\raw\SMSSpamCollection
```

Both should print `True`. If the dataset is missing, follow the UCI download instructions in [README.md](README.md); the experiment expects the extracted text file at the path above. The dataset is ignored by Git.

Run all unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`OK` means all discovered tests passed. A failed test includes its name and a traceback. These are unit checks, not a measure of model performance.

**Output convention:** default experiments write to `results/` and overwrite their existing files. Examples with `--output data/rehearsal_...` put tables and figures in separate folders under the Git-ignored `data/` directory. Task 1 additionally writes `data/splits/split_seed_<seed>.json` regardless of `--output`; the same seed overwrites that manifest. Use separate output paths to compare runs.

All scripts accept `--dataset` and `--output`. To see a script's own help, for example:

```powershell
.\.venv\Scripts\python.exe experiments/03_logistic_regression.py --help
```

Use the **same dataset and seed** when comparing tasks 1–3 on a common split. Tasks 4–7 currently fix the seed and other settings in their scripts; their options are limited to `--dataset` and `--output`.

## Task 1 — Data analysis

Run all three test files, or just one:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_01 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_01 -p test_descriptive.py -v
```

Default experiment (seed 42, `free` and `win`):

```powershell
.\.venv\Scripts\python.exe experiments/01_data_analysis.py
```

Compare a different pair without overwriting the default summary and figures:

```powershell
.\.venv\Scripts\python.exe experiments/01_data_analysis.py --words call now --output data/rehearsal_t1_call_now
```

Try a different split; use this same seed in tasks 2 and 3 if you want to compare their corresponding partitions:

```powershell
.\.venv\Scripts\python.exe experiments/01_data_analysis.py --seed 123 --words free win --output data/rehearsal_t1_seed123
```

`--words` takes exactly two individual tokens. The first is the row variable and the second is the column variable. Compare `counts`, `joint`, `joint_minus_independent`, and `independence_check` overall and within classes. The check is an empirical numerical comparison, not a significance test. Read `tables/01_summary.json`, the three `figures/01_*.png` files, and [TASK_01_RESULTS_GUIDE.md](TASK_01_RESULTS_GUIDE.md).

## Task 2 — Naive Bayes

Tests, with an example of running only the model test file:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_02 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_02 -p test_naive_bayes.py -v
```

Default experiment (seed 42, multinomial Dirichlet alpha 2):

```powershell
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py
```

Compare two stronger/weaker smoothing settings, keeping outputs separate:

```powershell
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --alpha 1.5 --output data/rehearsal_t2_alpha15
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --alpha 4 --output data/rehearsal_t2_alpha4
```

Try the same alternative seed used in the task 1 example:

```powershell
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --seed 123 --alpha 2 --output data/rehearsal_t2_seed123
```

`--alpha` must be finite and greater than 1 for the experiment's interior MAP comparison. It changes the multinomial MAP, mean, and integrated configurations; MLE uses observed counts and Bernoulli has its own fixed alpha in this script. Compare coverage, log loss, zero-probability diagnostics, and out-of-vocabulary counts in `tables/02_naive_bayes.json`; `predictions/02_validation_probabilities.json` has per-message probabilities. MLE accuracy on a subset is not directly comparable with full-coverage accuracy.

Optional independent scikit-learn check (this package is not in `requirements.txt`):

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn
.\.venv\Scripts\python.exe experiments/02_naive_bayes.py --compare-sklearn --output data/rehearsal_t2_reference
```

Read `tables/02_sklearn_comparison.json` for the matched fixed-probability reference comparisons. Scikit-learn is optional validation, not the core implementation.

## Task 3 — Logistic regression

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_03 -v
.\.venv\Scripts\python.exe experiments/03_logistic_regression.py
```

Compare learning rates using the same split and 20 epochs:

```powershell
.\.venv\Scripts\python.exe experiments/03_logistic_regression.py --rates 0.05 0.1 0.5 --epochs 20 --output data/rehearsal_t3_rates
```

Change regularization, mini-batch size, and training duration:

```powershell
.\.venv\Scripts\python.exe experiments/03_logistic_regression.py --rates 0.1 0.5 --epochs 30 --batch-size 64 --l2 0.01 --output data/rehearsal_t3_l2
```

Try an alternative split:

```powershell
.\.venv\Scripts\python.exe experiments/03_logistic_regression.py --seed 123 --rates 0.1 0.5 1 --output data/rehearsal_t3_seed123
```

The script runs **both** batch GD and mini-batch SGD for each rate; `--batch-size` sets the latter. Rates must be positive and finite, epochs and batch size positive, and L2 finite and nonnegative. Read `tables/03_logistic_regression.json` and `figures/03_learning_curves.png`. Each curve records training BCE plus L2, while validation log loss is BCE without the penalty. Mini-batch SGD performs multiple updates per epoch, unlike batch GD.

## Task 4 — Evaluation and information theory

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_04 -v
.\.venv\Scripts\python.exe experiments/04_evaluation.py
.\.venv\Scripts\python.exe experiments/04_evaluation.py --output data/rehearsal_t4
```

The script fixes seed 42, 10 ECE bins, and model settings; it does **not** accept flags to change those. It evaluates the selected configurations on the test split and writes `tables/04_evaluation.json`. Avoid repeatedly selecting settings based on test results.

Explore threshold and bin choices on a **toy example**, without changing the experiment:

```powershell
.\.venv\Scripts\python.exe -c "from sms_spam.metrics import classification_metrics, expected_calibration_error; y=[1,1,0,0]; p=[0.8,0.5,0.9,0.2]; print('threshold 0.5:', classification_metrics(y,p,0.5)); print('threshold 0.8:', classification_metrics(y,p,0.8)); print('ECE, 2 bins:', expected_calibration_error(y,p,2)); print('ECE, 4 bins:', expected_calibration_error(y,p,4))"
```

The decision rule is `p > threshold`; an exact tie predicts ham. Different ECE bins can yield different values. Compare confusion counts, precision/recall, log loss, Brier and ECE; observed loss reduction versus baseline is not automatically true mutual information.

## Task 5 — Calibration and decision costs

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_05 -v
.\.venv\Scripts\python.exe experiments/05_calibration_and_cost.py
.\.venv\Scripts\python.exe experiments/05_calibration_and_cost.py --output data/rehearsal_t5
```

The script fixes the split, model settings, 10 bins, and costs FP=10/FN=2. Temperature is selected on validation by log loss and applied to test. Outputs: `tables/05_calibration_and_cost.json`, `figures/05_reliability.png`, and `figures/05_threshold_cost.png`.

Explore temperature and costs on toy logits and labels:

```powershell
.\.venv\Scripts\python.exe -c "from sms_spam.calibration import temperature_probabilities; z=[-2,0,2]; print('T=0.5:', temperature_probabilities(z,0.5)); print('T=1:', temperature_probabilities(z,1)); print('T=2:', temperature_probabilities(z,2))"
.\.venv\Scripts\python.exe -c "from sms_spam.decision import cost_threshold, empirical_cost; y=[1,0,1]; p=[0.8,0.9,0.7]; print('FP 10, FN 2 threshold:', cost_threshold(10,2)); print('cost at 0.5:', empirical_cost(y,p,0.5,10,2)); print('cost at 5/6:', empirical_cost(y,p,5/6,10,2)); print('equal-cost threshold:', cost_threshold(1,1))"
```

At a tie the project predicts ham (`p > threshold`). A theoretical threshold minimizes expected cost under its assumptions; a test sample's lowest observed cost may be at another threshold. Select any empirical threshold on validation, not by optimizing the plotted test curve.

## Task 6 — Shift, importance sampling, and mixtures

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_06 -v
.\.venv\Scripts\python.exe experiments/06_shift_and_sampling.py
.\.venv\Scripts\python.exe experiments/06_shift_and_sampling.py --output data/rehearsal_t6
```

The script fixes its source setup, target priors, proposal priors, sample sizes, and repetition counts; only dataset/output paths are flags. Its outputs are `tables/06_shift_and_sampling.json` and `figures/06_shift_and_sampling.png`. Resampled test-pool draws use replacement and can repeat messages; they are not new independent SMS messages.

Explore different target priors and proposal weights on small inputs:

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np; from sms_spam.shift import correct_logits; from sms_spam.logistic import sigmoid; z=np.log(0.4/0.6); print('target 0.2:', sigmoid(correct_logits(z,0.2,0.2))); print('target 0.5:', sigmoid(correct_logits(z,0.2,0.5)))"
.\.venv\Scripts\python.exe -c "from sms_spam.sampling import importance_weights, importance_estimate, mixture_moments; w=importance_weights([0.5,0.5],[0.75,0.25]); print('weights:', w); print('estimate:', importance_estimate([1,1,1,3],[0,0,0,1],w)); print('mixture:', mixture_moments([0.2,0.8]))"
```

Prior correction assumes label shift and an appropriate source posterior/prior. Importance sampling needs proposal support wherever the target has positive probability; rare proposal classes can cause large weights and high variance.

## Task 7 — Paired statistical validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_07 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_07 -p test_inference.py -v
.\.venv\Scripts\python.exe experiments/07_paired_validation.py
.\.venv\Scripts\python.exe experiments/07_paired_validation.py --output data/rehearsal_t7
```

The script fixes its seed, 10,000 bootstrap repetitions, comparison family, family alpha, and power alternative; only dataset/output paths are flags. It writes `tables/07_paired_validation.json` and `figures/07_paired_accuracy.png`. Interpret paired differences in the order of the named models. Group bootstrap and template checks are sensitivity analyses based on the script's grouping rule.

Try different significance levels, alternatives, and numbers of comparisons on a toy example:

```powershell
.\.venv\Scripts\python.exe -c "from sms_spam.inference import mcnemar, mcnemar_power, bonferroni; r=mcnemar([True]*5,[False]*5); print('5 versus 0:', r); print('Bonferroni, 3 comparisons:', bonferroni(r['p_value'],3)); print('power, alpha=.05:', mcnemar_power(6,0.05,0.75)); print('power, alpha=.05/3:', mcnemar_power(6,0.05/3,0.75))"
```

`mcnemar_power` conditions on the given discordant count and assumes the specified alternative win probability. A p-value is not the probability that the null hypothesis is true. Bonferroni applies to a prespecified family of comparisons; the saved individual 95% intervals should not automatically be interpreted as simultaneous 95% intervals.

## Using a different dataset path

Every experiment accepts an explicit dataset path. For example, with a path containing spaces, use PowerShell quotes:

```powershell
.\.venv\Scripts\python.exe experiments/01_data_analysis.py --dataset 'C:\path with spaces\SMSSpamCollection' --output data/rehearsal_custom_dataset
```

The file must have the expected `ham` or `spam`, tab, message format. If the dataset changes, record the checksum and rerun the dependent experiments on a consistent split.
