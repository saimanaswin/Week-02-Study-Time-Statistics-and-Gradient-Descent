# Week 02 - Study-Time Statistics

## Purpose and limitations

Explore descriptive statistics and gradient descent. Eight fictional observations do not establish causation or represent a population. The 25-hour outlier is invalid for a daily measurement.

## Data provenance and plan

Self-created synthetic study hours and quiz marks: `[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]` and `[45, 53, 51, 65, 70, 76, 82, 94]`. Walkthrough and optimization inputs reproduce the supplied Sheet 3 examples. No external dataset is used. Reproduce the walkthrough, compute statistics, test outlier and constant cases, then compare three learning rates and save evidence. NumPy and Matplotlib are the direct dependencies.

## Repository structure

```text
.
├── outputs/
│   ├── actual_output.txt
│   ├── calculation_steps.txt
│   ├── gradient_descent_history.csv
│   ├── loss_vs_iteration.png
│   ├── test_report.csv
│   └── walkthrough_output.txt
├── walkthrough/
│   ├── lesson.py
│   ├── statistics_workshop.py
│   └── learn_one_weight.py
├── study_time_statistics.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Execution (Windows PowerShell)

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python walkthrough/lesson.py
python walkthrough/statistics_workshop.py
python walkthrough/learn_one_weight.py
python study_time_statistics.py
```

On macOS/Linux activate with `source .venv/bin/activate`. To regenerate console evidence:

```powershell
python study_time_statistics.py > outputs/run_console_output.txt
python walkthrough/lesson.py > outputs/walkthrough_output.txt
python walkthrough/statistics_workshop.py >> outputs/walkthrough_output.txt
python walkthrough/learn_one_weight.py >> outputs/walkthrough_output.txt
```

The main script writes `actual_output.txt`, `test_report.csv`, `gradient_descent_history.csv`, and `loss_vs_iteration.png`. Manual calculation notes are in `calculation_steps.txt`. Validation checks print PASS or FAIL.

## Calculation conventions

- Population variance and covariance use `ddof=0` (divide by `n`).
- Sample variance and sample standard deviation use `ddof=1` (divide by `n-1`).
- Pearson correlation is undefined when either input has zero standard deviation; the script returns `None`.
- The dot product example is `[2, 3] · [4, 5] = 23`.
- Gradient descent minimizes mean squared error for `x=[1,2,3]`, `y=[2,4,6]`, starting at `w=0`. Each learning-rate run performs 20 updates.

## Observations

- Replacing the final 6-hour value with 25 increases the mean from 3.375000 to 5.750000; the median remains 3.250000; population variance rises from 1.859375 to 53.812500.
- Pearson correlation for the study-hour and quiz-mark pairs is approximately 0.983756. This is a descriptive linear association, not evidence of causation.
- The constant-vector correlation is undefined.
- The learning rate with the fastest loss reduction in this particular 20-update example is not guaranteed to be best for other datasets or objectives.
