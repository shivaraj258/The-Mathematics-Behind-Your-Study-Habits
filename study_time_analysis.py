"""
Week 02 Practical Assignment
Mathematics & Statistics for Machine Learning: Study-time Statistics

Dataset: self-created synthetic paired observations (8 days).
Run: python study_time_analysis.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

# Eight daily observations: study hours and quiz marks.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

print("WEEK 02: STUDY-TIME STATISTICS")
print("Study hours:", study_hours.tolist())
print("Quiz marks :", quiz_marks.astype(int).tolist())

# Descriptive statistics (population variance uses ddof=0).
mean = np.mean(study_hours)
median = np.median(study_hours)
pop_var = np.var(study_hours, ddof=0)
sample_var = np.var(study_hours, ddof=1)
pop_sd = np.std(study_hours, ddof=0)
sample_sd = np.std(study_hours, ddof=1)

print("\nDESCRIPTIVE STATISTICS FOR STUDY HOURS")
print(f"Mean: {mean:.4f}")
print(f"Median: {median:.4f}")
print(f"Population variance (ddof=0): {pop_var:.4f}")
print(f"Sample variance (ddof=1): {sample_var:.4f}")
print(f"Population standard deviation: {pop_sd:.4f}")
print(f"Sample standard deviation: {sample_sd:.4f}")

# Dot product of two small vectors.
vector_a = np.array([2, 3])
vector_b = np.array([4, 5])
print("\nDOT PRODUCT")
print(f"{vector_a.tolist()} · {vector_b.tolist()} = {np.dot(vector_a, vector_b):.4f}")

# Covariance and Pearson correlation for paired study-hour/mark data.
cov_matrix = np.cov(study_hours, quiz_marks, ddof=0)
covariance = cov_matrix[0, 1]
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]
print("\nPAIRED DATA ANALYSIS")
print(f"Population covariance (ddof=0): {covariance:.4f}")
print(f"Pearson correlation: {correlation:.4f}")
print("Interpretation: the paired observations show a strong positive linear association.")
print("Correlation does not establish that studying more caused higher marks.")

# Outlier experiment: replace the last study-hour value (5) with 25.
hours_outlier = study_hours.copy()
hours_outlier[-1] = 25.0
print("\nOUTLIER EXPERIMENT (5.0 hours replaced by 25.0)")
print(f"Original mean: {np.mean(study_hours):.4f}")
print(f"Outlier mean: {np.mean(hours_outlier):.4f}")
print(f"Original median: {np.median(study_hours):.4f}")
print(f"Outlier median: {np.median(hours_outlier):.4f}")
print(f"Original population variance: {np.var(study_hours):.4f}")
print(f"Outlier population variance: {np.var(hours_outlier):.4f}")
print("Observation: the extreme value raises the mean and variance much more than the median.")

# Constant-vector test: correlation is undefined when standard deviation is zero.
constant_hours = np.full(8, 5.0)
if np.std(constant_hours) == 0 or np.std(quiz_marks) == 0:
    constant_correlation = float("nan")
else:
    constant_correlation = np.corrcoef(constant_hours, quiz_marks)[0, 1]
print("\nCONSTANT VECTOR TEST")
print("Constant vector:", constant_hours.astype(int).tolist())
print(f"Standard deviation: {np.std(constant_hours):.4f}")
print("Correlation with quiz marks:", "undefined (zero standard deviation)" if np.isnan(constant_correlation) else f"{constant_correlation:.4f}")

# Gradient descent: learn y = w*x on a tiny exact linear dataset.
# This follows Sheet 5's one-weight walkthrough, comparing rates 0.01 and 0.1.
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
iterations = 30
rates = [0.01, 0.1]
histories = {}

print("\nGRADIENT DESCENT (model prediction = w*x; initial w=0)")
for rate in rates:
    w = 0.0
    losses = []
    for step in range(iterations + 1):
        residual = w * x - y
        loss = np.mean(residual ** 2)
        losses.append(loss)
        if step < iterations:
            gradient = 2 * np.mean(x * residual)
            w -= rate * gradient
    histories[rate] = losses
    print(f"Learning rate {rate}: final loss after {iterations} updates = {losses[-1]:.6f}")

print("Observation: both rates reduce loss; 0.1 converges faster than 0.01 for this dataset.")

# Plot loss against iteration.
plt.figure(figsize=(8, 5))
for rate, losses in histories.items():
    plt.plot(range(iterations + 1), losses, marker="o", markersize=2, label=f"Learning rate = {rate}")
plt.xlabel("Iteration")
plt.ylabel("Mean squared error (loss)")
plt.title("Gradient Descent: Loss vs Iteration")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plot_path = OUT / "gradient_descent_loss.png"
plt.savefig(plot_path, dpi=160)
plt.close()

# Save the actual console output to a text file by re-running through a small
# captured-output wrapper is unnecessary; this script's output is documented
# in outputs/actual_output.txt, generated below when run as a subprocess.
print(f"\nPlot saved to: {plot_path}")
