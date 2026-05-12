import pandas as pd

# Load dataset
df = pd.read_csv("heart.csv")

# Show first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Info:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nDataset Summary:")
print(df.describe())

from sklearn.model_selection import train_test_split

# Feature and Target Split
X = df.drop("Target", axis=1)
y = df["Target"]

# Train, Validation, Test Split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

print("\n--- MODEL TRAINING START ---")

for name, model in models.items():
    model.fit(X_train, y_train)
    print(name, "trained successfully")
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n--- PERFORMANCE EVALUATION ---")

results = []

for name, model in models.items():
    y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)

print(results_df)

import matplotlib.pyplot as plt
import seaborn as sns

sns.barplot(x="Model", y="Accuracy", data=results_df)
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1.1)
plt.show()

sns.barplot(x="Model", y="F1 Score", data=results_df)
plt.title("Model F1 Score Comparison")
plt.ylim(0, 1.1)
plt.show()

sns.countplot(x="Target", data=df)
plt.title("Heart Disease vs No Heart Disease Count")
plt.show()

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()


print("\n--- USER INPUT PREDICTION ---")

age = int(input("Enter Age: "))
gender = int(input("Enter Gender (1=Male, 0=Female): "))
chest_pain = int(input("Chest Pain? (1=Yes, 0=No): "))
bp = int(input("Enter Blood Pressure: "))
cholesterol = int(input("Enter Cholesterol: "))
heart_rate = int(input("Enter Heart Rate: "))
smoking = int(input("Smoking? (1=Yes, 0=No): "))
exercise = int(input("Exercise? (1=Yes, 0=No): "))

user_data = [[age, gender, chest_pain, bp, cholesterol, heart_rate, smoking, exercise]]

prediction = models["Random Forest"].predict(user_data)

if prediction[0] == 1:
    print("\nResult: Patient may have Heart Disease")
else:
    print("\nResult: Patient may not have Heart Disease")