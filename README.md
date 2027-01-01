# Predicting Personal Loan Acceptance

## Team
- Abdullah Darawish — Student ID: 22211577
- Second team member — name and student ID to be added after confirmation

## Project description
This project uses the Personal Loan Modeling dataset to predict whether a customer accepted a personal loan offer. It implements the three methods proposed in Milestone 1: Logistic Regression, a Neural Network with one hidden layer, and K-Means clustering. A majority-class baseline is included for comparison.

The project analyzes campaign responses. The target records acceptance of the offer; it does not measure repayment ability or credit eligibility.

## Dataset
- Dataset: [Personal Loan Modeling — Kaggle](https://www.kaggle.com/datasets/teertha/personal-loan-modeling)
- File: `data/Bank_Personal_Loan_Modelling.csv`
- Records: 5,000
- Columns: 14
- Target: `Personal Loan` (1 = accepted, 0 = declined)

The original CSV is included because it is smaller than 25 MB.

## Files
- `project_code.py` — complete experiment implementation using NumPy.
- `Loan_Acceptance_Final.ipynb` — notebook for initial exploration and running the experiment.
- `create_report.py` — creates the PDF report from the saved results.
- `data/Bank_Personal_Loan_Modelling.csv` — original dataset used.
- `outputs/` — test metrics, cross-validation results, JSON summary, and plots.
- `Abdullah_Darawish_Final_Report_DRAFT.pdf` — current seven-page report draft.
- `requirements.txt` — Python packages.

## Methods and experiment design
- The data are split into 4,000 training and 1,000 test records using stratification and fixed random seed 42.
- ID and ZIP Code are excluded. The same 11 input features are used for both classifiers and K-Means.
- Only the six numeric features (Age, Experience, Income, Family, CCAvg, and Mortgage) are standardized. Education and the four binary account indicators are left unchanged.
- Scaling values are calculated from training data only. During five-fold cross-validation, each fold calculates its own scaling values from that fold's training portion.
- Logistic Regression is trained using the sigmoid function and batch gradient descent.
- The Neural Network has one hidden layer and uses sigmoid activation, forward propagation, and backpropagation.
- K-Means uses k = 2 and is fitted using training features without target labels. The target is used only after clustering to calculate acceptance rates.
- The test set is used only for the final evaluation.

## How to run
1. Install Python 3.10 or later.
2. Open a terminal in the project folder.
3. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the full experiment:

   ```bash
   python project_code.py
   ```

5. Or open `Loan_Acceptance_Final.ipynb` in Jupyter and run all cells from top to bottom.
6. To regenerate the PDF report after the results are updated, run:

   ```bash
   python create_report.py
   ```

The results and plots are saved in the `outputs` folder.

## Current experiment results
On the held-out 1,000-record test set:

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.904 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.950 | 0.811 | 0.625 | 0.706 | 0.964 |
| Neural Network | 0.980 | 0.975 | 0.813 | 0.886 | 0.987 |

The neural network identified 78 of the 96 customers who accepted the offer and produced 2 false positives. K-Means formed two test clusters: 261 customers with a 32.57% acceptance rate, and 739 customers with a 1.49% acceptance rate. These values are specific to the fixed split and settings saved in `outputs/results.json`.

## Reproducibility
The random seed is fixed at 42. The test metrics in the report are generated from `project_code.py`. If code or settings are changed, rerun the experiment and regenerate the report so the numbers remain consistent.

## GitHub submission reminder
Create a public GitHub repository, add the second team member as a collaborator, and paste the repository URL on the report title page. Both members must commit their own work from their own accounts. The assignment requires at least 10 meaningful commits in total. Do not create commits on behalf of the other member.

## Academic integrity
Both team members should review and understand every code cell, result, and report section before submission. Update the team details and contribution table to reflect the actual work completed by each member. Cite the course material, dataset, paper, libraries, and AI assistance as required by the assignment.
## Team Information

This project was completed individually by:

| Student Name | Student ID |
|---|---|
| Abdullah Darawish | 22211577 |

## Individual Contributions

Since this is an individual project, all project tasks and responsibilities were completed by the student.

The contributions include:

1. Defining the project problem and objectives.
2. Selecting and exploring the original Personal Loan Modeling dataset.
3. Performing data preprocessing and data quality checks.
4. Implementing Logistic Regression and Neural Network models.
5. Applying K-Means clustering.
6. Evaluating the models and comparing their results.
7. Preparing visualizations, documenting the results, and writing the project report.

All project files, code, and documentation are maintained in this repository.


 ## Model Evaluation Results

The two classification models were evaluated using the same 1,000 test records. Accuracy, Precision, Recall, F1-score, and AUC were used to compare their performance.

### Evaluation Metrics

- **Accuracy:** Measures the proportion of all predictions that were correct.
- **Precision:** Measures how many customers predicted as accepting the loan actually accepted it.
- **Recall:** Measures how many actual accepting customers were correctly identified.
- **F1-score:** Combines Precision and Recall into one measure.
- **AUC:** Measures how well the model distinguishes between accepted and declined customers across different decision thresholds.

### Test Results

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.904 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.950 | 0.811 | 0.625 | 0.706 | 0.964 |
| Neural Network | 0.980 | 0.975 | 0.812 | 0.886 | 0.987 |

### Confusion Matrix Results

| Model | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| Logistic Regression | 60 | 14 | 36 | 890 |
| Neural Network | 78 | 2 | 18 | 902 |

### Results Interpretation

The Neural Network achieved better results than Logistic Regression across all five evaluation metrics.

The Neural Network achieved 98.0% accuracy, compared with 95.0% for Logistic Regression. It also achieved higher precision (0.975), recall (0.812), F1-score (0.886), and AUC (0.987).

The Neural Network correctly identified 78 of the 96 customers who accepted the loan and produced only 2 false positives. In comparison, Logistic Regression identified 60 accepted customers and produced 14 false positives.

The majority baseline achieved 90.4% accuracy but failed to identify any customers who accepted the offer. This demonstrates why accuracy alone is not sufficient when the dataset is imbalanced.

### Cross-Validation Results

Five-fold cross-validation was used to select the model settings based on the mean validation F1-score.

- Logistic Regression: 0.6727
- Neural Network: 0.8393

The Neural Network achieved a higher mean validation F1-score, which is consistent with its better performance on the test set.

### Conclusion

Based on the test results, the Neural Network performed better than Logistic Regression in identifying customers who accepted the personal loan offer. However, these results apply to the selected dataset and test split and do not guarantee the same performance on future marketing campaigns.
