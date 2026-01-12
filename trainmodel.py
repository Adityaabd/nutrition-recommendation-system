import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
import joblib

df = pd.read_csv("datasets.csv")

X = df['craving']
y = df['nutrient_deficiency']

le = LabelEncoder()
X_encoded = le.fit_transform(X)
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded.reshape(-1,1), y_encoded, test_size=0.2, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Naive Bayes": MultinomialNB()
}

best_model = None
best_accuracy = 0

print("\nModel Accuracies\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc*100:.2f}%")
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

joblib.dump(best_model, "best_model.pkl")
joblib.dump(le, "label_encoder.pkl")
df.to_csv("datasets.csv", index=False)

print("\nBest Model Saved with Accuracy:", best_accuracy*100)
