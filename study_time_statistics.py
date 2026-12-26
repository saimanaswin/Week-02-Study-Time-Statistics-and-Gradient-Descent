from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

hours = np.array([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 6], dtype=float)
marks = np.array([45, 53, 51, 65, 70, 76, 82, 94], dtype=float)

def summary(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std": float(np.std(values, ddof=0)),
        "sample_std": float(np.std(values, ddof=1)),
    }

def correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def gradient_descent(rate, steps=20):
    x = np.array([1., 2., 3.])
    y = 2 * x
    weight = 0.0
    history = []
    for step in range(steps + 1):
        residual = weight * x - y
        loss = float(np.mean(residual ** 2))
        gradient = float(2 * np.mean(x * residual))
        history.append((step, weight, loss, gradient))
        if step < steps:
            weight -= rate * gradient
    return history

def run():
    outlier_hours = hours.copy()
    outlier_hours[-1] = 25.0
    constant_hours = np.full(8, 5.0)
    normal = summary(hours)
    changed = summary(outlier_hours)

    lines = [
        f"Study hours: {hours.tolist()}",
        f"Quiz marks: {marks.tolist()}",
        "",
        "Descriptive statistics (hours):",
    ]
    for key, value in normal.items():
        lines.append(f"{key.replace('_', ' ').title()}: {value:.6f}")
    lines += [
        "",
        f"Dot product [2, 3] · [4, 5]: {np.dot([2, 3], [4, 5]):.6f}",
        f"Population covariance (hours, marks): {np.cov(hours, marks, ddof=0)[0, 1]:.6f}",
        f"Pearson correlation (hours, marks): {correlation(hours, marks):.6f}",
        f"Correlation with constant vector: {correlation(constant_hours, marks)} (undefined)",
        "",
        "Outlier test (replace final 6 hours with 25 hours):",
    ]
    for key in ("mean", "median", "population_variance"):
        lines.append(f"{key.replace('_', ' ').title()}: {normal[key]:.6f} -> {changed[key]:.6f}")

    rates = (0.01, 0.05, 0.1)
    histories = {rate: gradient_descent(rate) for rate in rates}
    lines += ["", "Gradient descent (one-weight MSE; 20 updates):"]
    for rate, rows in histories.items():
        lines.append(
            f"Rate {rate}: initial loss={rows[0][2]:.9f}, "
            f"final loss={rows[-1][2]:.9f}, final weight={rows[-1][1]:.9f}"
        )

    with (OUT / "gradient_descent_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rate", "iteration", "weight", "loss", "gradient"])
        for rate, rows in histories.items():
            for row in rows:
                writer.writerow([rate, *row])

    plt.figure()
    for rate, rows in histories.items():
        plt.plot([r[0] for r in rows], [r[2] for r in rows], marker="o", markersize=3, label=str(rate))
    plt.xlabel("Iteration (updates completed)")
    plt.ylabel("Mean squared error")
    plt.title("Gradient descent: loss versus iteration")
    plt.legend(title="Learning rate")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    tests = []
    def check(name, inputs, expected, actual, passed):
        tests.append([name, inputs, expected, str(actual), "PASS" if passed else "FAIL"])

    check("T1", "Original hours", "Mean = 3.375", normal["mean"], np.isclose(normal["mean"], 3.375))
    check("T2", "Original hours", "Population variance = 1.859375", normal["population_variance"], np.isclose(normal["population_variance"], 1.859375))
    check("T3", "Replace 6 with 25", "Mean and variance increase; median unchanged",
          changed, changed["mean"] > normal["mean"] and changed["median"] == normal["median"] and changed["population_variance"] > normal["population_variance"])
    check("T4", "Constant vector [5]*8", "Correlation is undefined (None)", correlation(constant_hours, marks), correlation(constant_hours, marks) is None)
    check("T5", "[2,3] dot [4,5]", "23", np.dot([2, 3], [4, 5]), np.dot([2, 3], [4, 5]) == 23)
    check("T6", "Learning rate 0.1, first update", "Weight = 1.866666667", gradient_descent(0.1)[1][1], np.isclose(gradient_descent(0.1)[1][1], 28/15))
    for rate, rows in histories.items():
        losses = np.array([row[2] for row in rows])
        check(f"T7-{rate}", f"Learning rate {rate}", "Loss decreases on every update", losses[-1], bool(np.all(np.diff(losses) <= 1e-12) and losses[-1] < losses[0]))

    with (OUT / "test_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Case", "Input", "Expected", "Actual", "Result"])
        writer.writerows(tests)

    lines += ["", "Validation checks:"]
    lines += [f"{row[0]}: {row[-1]}" for row in tests]
    lines.append(f"Overall: {'PASS' if all(row[-1] == 'PASS' for row in tests) else 'FAIL'} ({sum(row[-1] == 'PASS' for row in tests)}/{len(tests)})")
    report = "\n".join(lines) + "\n"
    (OUT / "actual_output.txt").write_text(report, encoding="utf-8")
    return report

if __name__ == "__main__":
    print(run(), end="")
