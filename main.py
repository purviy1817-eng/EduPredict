import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = ["study_hours", "attendance_percentage", "days_before_exam"]

SUBJECT_FILES = {
    "maths": "Maths.csv",
    "science": "Science.csv",
    "english": "English.csv"
}


def load_data(subject):
    filename = SUBJECT_FILES[subject]
    df = pd.read_csv(filename)
    return df


def train_model(df):
    X = df[FEATURES]
    y = df["pass"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, accuracy


def get_subject_difficulty(df):
    pass_rate = df["pass"].mean() * 100

    if pass_rate >= 70:
        rating = "Easy"
    elif pass_rate >= 45:
        rating = "Medium"
    else:
        rating = "Hard"

    return rating, round(pass_rate, 1)


def get_performance_level(probability):
    if probability >= 0.75:
        return "High Chance of Passing"
    elif probability >= 0.40:
        return "Moderate Chance"
    else:
        return "At Risk"


def get_study_recommendation(study_hours, probability):
    if probability >= 0.75:
        return "Your current study routine is on track. Maintain at least {:.1f} study hours daily.".format(study_hours)

    gap = 0.75 - probability
    extra_hours = round((gap / 0.1) * 0.5, 1)
    extra_hours = max(extra_hours, 0.5)

    return "Increase study time by {} hours daily to improve your chances of passing.".format(extra_hours)


def get_personalized_tips(attendance_percentage, study_hours, days_before_exam):
    tips = []

    if attendance_percentage < 75:
        tips.append("Attendance is below 75%. Improve attendance to increase your chances of passing.")

    if study_hours < 2:
        tips.append("Study hours are quite low. Try to build a fixed daily study slot, even if short.")

    if days_before_exam <= 3 and study_hours < 3:
        tips.append("Very few days remain before the exam. Focus on revision of important topics only.")

    if not tips:
        tips.append("You are doing well. Keep revising regularly and attempt practice papers.")

    return tips


def main():
    print("=" * 55)
    print("EduPredict - AI Result Predictor")
    print("=" * 55)

    subject = input("Choose subject (maths/science/english): ").strip().lower()

    if subject not in SUBJECT_FILES:
        print("Invalid subject.")
        return

    try:
        df = load_data(subject)
        model, accuracy = train_model(df)

        difficulty_rating, pass_rate = get_subject_difficulty(df)

        study_hours = float(input("Enter average daily study hours: "))
        attendance_percentage = float(input("Enter attendance percentage: "))
        days_before_exam = float(input("Enter days before exam: "))

        new_student = pd.DataFrame(
            [[study_hours, attendance_percentage, days_before_exam]],
            columns=FEATURES
        )

        prediction = model.predict(new_student)[0]
        probability = model.predict_proba(new_student)[0][1]

        performance_level = get_performance_level(probability)

        recommendation = get_study_recommendation(
            study_hours, probability
        )

        tips = get_personalized_tips(
            attendance_percentage,
            study_hours,
            days_before_exam
        )

        print("\n----------------- PREDICTION REPORT -----------------")

        print("Subject:", subject.capitalize())
        print("Subject Difficulty: {} (Historical pass rate: {}%)".format(difficulty_rating, pass_rate))
        print("Model Test Accuracy: {:.1f}%".format(accuracy * 100))

        print("-" * 55)

        print("Will the student pass?:", "Yes" if prediction == 1 else "No")
        print("Confidence Score: {:.1f}%".format(probability * 100))
        print("Performance Level:", performance_level)

        print("-" * 55)

        print("Study Recommendation:", recommendation)
        print("Personalized Tips:")

        for tip in tips:
            print("-", tip)

        print("-" * 55)

    except FileNotFoundError:
        print("Dataset file not found. Please check the CSV files.")

    except ValueError as error:
        print("Invalid input:", error)


if __name__ == "__main__":
    while True:
        main()

        again = input("\nPredict for another student? (y/n): ").strip().lower()

        if again != "y":
            break