# EduPredict
An ML-powered student result predictor using Logistic Regression to estimate pass/fail probability based on study hours, attendance, and exam preparation time.
# EduPredict – AI Student Result Predictor

**EduPredict** is a machine learning-based project that predicts a student's likelihood of passing or failing an examination based on key academic indicators such as daily study hours, attendance percentage, and the number of days remaining before the exam.

The project uses **Logistic Regression**, a supervised machine learning algorithm, to analyse sample student data and generate predictions for three subjects: Mathematics, Science, and English.

## Features

- **Pass/Fail Prediction:** Predicts whether a student is likely to pass or fail based on the provided academic inputs.
- **Confidence Score:** Displays the model's estimated probability of passing.
- **Performance Classification:** Categorises predictions into High Chance of Passing, Moderate Chance, or At Risk.
- **Subject Difficulty Analysis:** Estimates subject difficulty based on the historical pass rate of the dataset.
- **Study Recommendations:** Suggests adjustments to daily study hours based on the predicted probability of passing.
- **Personalised Tips:** Provides guidance based on attendance, study habits, and proximity to the examination.
- **Model Accuracy:** Evaluates the trained model using a test dataset.

## Machine Learning Approach

The project uses **Logistic Regression** for binary classification, with the following input features:

- `study_hours` – Average daily study hours.
- `attendance_percentage` – Student's attendance percentage.
- `days_before_exam` – Number of days remaining before the examination.

The target variable is `pass`, where:
- `1` represents passing.
- `0` represents failing.

The dataset is split into training and testing subsets using `train_test_split`, and the model is evaluated using Accuracy Score.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Logistic Regression
- CSV datasets

## Dataset

The project uses three subject-specific datasets:

- `maths.csv`
- `science.csv`
- `english.csv`

Each dataset contains sample student records with academic indicators and pass/fail outcomes. The datasets are synthetic and intended for demonstration and educational purposes.

## Purpose

EduPredict aims to demonstrate how machine learning can be applied to educational data to identify potential academic risks and provide data-driven study recommendations. It serves as a prototype for an educational support tool, not a definitive measure of a student's academic ability or future performance.

---

*EduPredict is an educational machine learning project. Its predictions are estimates based on sample data and should not be treated as guaranteed examination outcomes.*
