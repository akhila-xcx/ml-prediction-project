# Breast Cancer Prediction using Decision Tree (DS Project)
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load the data
data = load_breast_cancer(as_frame=True)
df = data.frame
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

# 2. Separate inputs (X) and output (y): 0 = malignant, 1 = benign
X = df.drop('target', axis=1)
y = df['target']

# 3. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 4. Train the model
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 5. Predict and evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
