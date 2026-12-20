# Week 02 – The Mathematics Behind Your Study Habits

## Project objective
Analyze eight paired daily observations of study hours and quiz marks using core mathematics and statistics for machine learning. The project also compares two gradient-descent learning rates and examines an outlier and a constant vector.

## Folder contents
- `lesson.py` – reproduces the Sheet 5 Hands-On Code Walkthrough with its supplied inputs.
- `study_time_analysis.py` – complete independent Week 2 practical task.
- `outputs/actual_output.txt` – actual console output from running the analysis.
- `outputs/gradient_descent_loss.png` – loss-versus-iteration plot.

## Dataset and provenance
The eight paired values are a self-created synthetic example for learning and demonstration; no external dataset or personal data was used.
- Study hours: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- Quiz marks: `[42, 48, 55, 62, 68, 74, 81, 88]`

## Requirements
- Python 3.9 or later (Python 3.11 recommended)
- NumPy
- Matplotlib

## Setup and execution
Open a terminal inside this `week-02-study-time-statistics` folder.

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies and run both scripts:

```bash
python -m pip install numpy matplotlib
python lesson.py
python study_time_analysis.py
```

The analysis script writes the plot to `outputs/gradient_descent_loss.png`. The captured output is in `outputs/actual_output.txt`.

## Calculation notes
- Mean: sum of the eight study-hour values divided by 8.
- Median: middle value after sorting (average of the 4th and 5th values).
- Population variance: `np.var(hours, ddof=0)`; denominator is `n`.
- Sample variance: `np.var(hours, ddof=1)`; denominator is `n-1`.
- Standard deviation: square root of the corresponding variance.
- Dot product: `[2, 3] · [4, 5] = 2×4 + 3×5 = 23`.
- Population covariance: `np.cov(study_hours, quiz_marks, ddof=0)[0, 1]`.
- Pearson correlation: `np.corrcoef(study_hours, quiz_marks)[0, 1]`.

## Gradient descent
The walkthrough's tiny regression example is retained: `x=[1,2,3]`, `y=[2,4,6]`, initial weight `w=0`, and mean-squared-error loss. The script runs 30 updates independently at learning rates `0.01` and `0.1`, resetting the initial weight each time. It records loss at every iteration and plots both histories.

## Key observations and interpretation
1. The paired synthetic data has a positive linear association between study hours and quiz marks. This is correlation, not proof that additional study time caused the marks to increase.
2. Replacing the final 5-hour observation with 25 hours makes the mean and population variance increase sharply, while the median changes little. Since a day has only 24 hours, 25 daily study hours should be checked against the data definition rather than silently removed.
3. A constant vector has standard deviation zero. Pearson correlation is undefined in this case because its denominator includes the standard deviation; the script handles this without dividing by zero.
4. Both gradient-descent learning rates reduce loss on the selected tiny dataset; `0.1` reduces it faster than `0.01` over the displayed iterations.

## Walkthrough reproduction
`lesson.py` uses the exact inputs and operations from the Sheet 5 walkthrough (`x=[2,4,6]`, dot product `[2,3]·[4,5]`, correlation of `x` with `x*2`, and the five-step weight update). Run it separately with `python lesson.py`.
