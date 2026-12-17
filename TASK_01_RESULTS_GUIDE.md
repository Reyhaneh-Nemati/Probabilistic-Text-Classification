# Task 1: interpreting the results

This guide describes the saved seed-42 training-set summary in `results/tables/01_summary.json`. Values can change with the data, seed, tokenizer, or cleaning rules. The experiment also saves the input SHA-256 and split IDs in `data/splits/split_seed_42.json`.

## From raw data to plots

Messages are normalized, grouped by identical normalized text, and deduplicated before a stratified 70/15/15 split. Groups with conflicting labels are removed. Vocabulary and statistics are computed on the training partition. The training sample contains 3,162 ham and 449 spam messages: 87.57% and 12.43%, respectively. An always-ham classifier would reach 87.57% accuracy on this training distribution while finding no spam; accuracy alone is insufficient. See `results/figures/01_class_counts.png`.

## Tokens and lengths

The training vocabulary contains 7,264 distinct tokens. Ham's frequent tokens include `i`, `you`, and `to`; spam's include `to`, `call`, `now`, and `free`. The frequency plots count occurrences, so a word repeated twice in one message contributes twice. The presence tables count messages, so the same repetition contributes once. Common words are not necessarily discriminative: compare their behavior in both classes. See `01_token_frequencies.png`.

Ham messages average 14.90 tokens, with population-style variance 146.51 and standard deviation 12.10. Spam messages average 25.26 tokens, variance 38.23, and standard deviation 6.18. Spam is longer on average in this sample; this does not mean every spam message is longer than every ham message. The histogram `01_message_lengths.png` uses common bins and fractions within each class, permitting comparison despite unequal class sizes. Token length depends on the tokenizer.

## Joint, marginal, conditional, and independence

For `free` (rows) and `win` (columns), 0 means absent and 1 means present:

| Training messages | win 0 | win 1 | Total |
|---|---:|---:|---:|
| free 0 | 3455 | 30 | 3485 |
| free 1 | 120 | 6 | 126 |
| Total | 3575 | 36 | 3611 |

The joint probability P(free=1, win=1) is 6/3611 = 0.001662. The marginals are P(free=1)=126/3611 = 0.03489 and P(win=1)=36/3611 = 0.00997. Under independence the joint would equal their product, about 0.000348; the difference is about 0.001314. P(win=1 | free=1)=6/126 = 4.76%, compared with 1.00% overall. The cell contains only six messages, so interpret it cautiously.

The experiment's `independence_check` compares **all** cells of the empirical joint table with products of the empirical marginals. `expected_joint` contains those products, `joint_minus_independent` contains observed minus expected, and `max_absolute_difference` summarizes the largest absolute discrepancy. `independent_within_tolerance` reports whether every discrepancy is at most the specified numerical tolerance, default 1e-12. This answers whether the empirical table is numerically equal to an independent table, not whether an underlying population is statistically independent. It is not a p-value or significance test. Changing the tolerance changes the Boolean result; a large tolerance is not evidence of independence.

The experiment separately computes tables within ham and within spam. These describe conditional independence given each observed class, which is relevant to the Naive Bayes assumption. The saved data have zero ham messages and six spam messages containing both words. A single word pair and sparse cells cannot establish that all features are conditionally independent.

## Word versus class

For `free`, rows are absence/presence and columns are ham/spam:

| | Ham | Spam |
|---|---:|---:|
| free absent | 3128 | 357 |
| free present | 34 | 92 |

P(spam | free)=92/126 = 73.02% describes class among messages containing `free`. P(free | spam)=92/449 = 20.49% describes word presence among spam. They have different denominators and answer different questions. Most spam messages do not contain this token. The training mutual information between `free` presence and class is approximately 0.0523 bits: a measure of association averaged across outcomes, not accuracy or evidence of causation. Class entropy is approximately 0.5417 bits.

## Reproduce and present

From the project directory in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests/task_01 -v
.\.venv\Scripts\python.exe experiments/01_data_analysis.py
.\.venv\Scripts\python.exe experiments/01_data_analysis.py --words call now --output data/rehearsal_call_now
```

The default experiment overwrites its summary and plots. A custom output directory preserves them, but the split manifest is still written under `data/splits`. For a presentation, state the question, preprocessing and split, class imbalance, observed class and word patterns, one hand-calculated joint and conditional probability, the independence comparison, and limitations. Report counts alongside probabilities, especially for sparse events. These are training-set descriptions, not held-out model performance.
