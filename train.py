import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# -----------------------------
# 1️⃣ Small Example Dataset
# -----------------------------
data = {
    "text": [
        "This product is very good",
        "I love this item",
        "Worst purchase ever",
        "Very bad quality",
        "Excellent product",
        "Not worth money"
    ],
    "label": [1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(data)

# -----------------------------
# 2️⃣ Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42
)

# -----------------------------
# 3️⃣ Set MLflow Experiment
# -----------------------------
mlflow.set_experiment("Sentiment_Analysis_Experiment")

C_values = [0.1, 1.0, 10.0]

# -----------------------------
# 4️⃣ Train Multiple Runs
# -----------------------------
for C in C_values:

    with mlflow.start_run(run_name=f"LR_C_{C}"):

        # Use Pipeline (Vectorizer + Model together)
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(C=C, max_iter=200))
        ])

        # Train
        pipeline.fit(X_train, y_train)

        # Predict
        predictions = pipeline.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, predictions)

        # Log parameters & metrics
        mlflow.log_param("C", C)
        mlflow.log_metric("accuracy", accuracy)

        # Log & register model
        mlflow.sklearn.log_model(
            pipeline,
            "model",
            registered_model_name="SentimentModel"
        )

        print(f"C={C} → Accuracy={accuracy}")

print("Training complete!")