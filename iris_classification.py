print("Hello! Welcome to my first data science project.")
print("I am learing python and machine learing.")
print("Project :Iris flower classification")
# Import required libraries

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Iris dataset

iris = sns.load_dataset("iris")

# Display first five rows

print(iris.head())
# Check dataset information

print("Dataset Shape:")
print(iris.shape)

print("\nColumn Names:")
print(iris.columns.tolist())

print("\nMissing Values:")
print(iris.isnull().sum())

print("\nSpecies Count:")
print(iris["species"].value_counts())
# Data Visualization

import matplotlib.pyplot as plt
import seaborn as sns

sns.pairplot(iris, hue="species")

plt.show()
# Step 6: Import Machine Learning Libraries

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 7: Separate Features and Target

X = iris.drop('species', axis=1)
y = iris['species']

# Step 8: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 9: Create and Train Model

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Step 10: Make Predictions

y_pred = model.predict(X_test)

# Step 11: Check Model Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))