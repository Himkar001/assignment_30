# Assignment Day 30 — Logistic Regression (AM + PM Sessions)

## Overview

This assignment focuses on understanding and implementing Logistic Regression using the Social Network Ads dataset. It is divided into four parts covering practical implementation, evaluation, theoretical understanding, and AI-assisted analysis.

---

# PART A — Concept Application

## 1. Data Loading & Exploration

### Code

```python
import pandas as pd

df = pd.read_csv("Social_Network_Ads.csv")

print(df.head())
print("Shape:", df.shape)
print("Columns:", df.columns)
print(df.info())
print(df.isnull().sum())
```

### Explanation

* Loads dataset using pandas
* Displays structure, columns, and data types
* Checks for missing values

### Output

* First 5 rows displayed
* Shape: (400, 5)
* No missing values

---

## 2. Data Preprocessing

### Code

```python
from sklearn.preprocessing import LabelEncoder

df = df.dropna()

le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']
```

### Explanation

* Removes missing values
* Encodes categorical feature (Gender)
* Separates features (X) and target (y)

### Output

* Gender converted into numeric values (0/1)
* X contains Age and EstimatedSalary
* y contains Purchased column

---

## 3. Train-Test Split

### Code

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### Explanation

* Splits dataset into training (80%) and testing (20%)
* Ensures reproducibility

### Output

* Training and testing datasets created

---

## 4. Feature Scaling

### Code

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### Explanation

* Standardizes features (mean = 0, std = 1)
* Prevents feature dominance due to scale differences

### Output

* Scaled feature values

---

## 5. Model Training

### Code

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)
```

### Explanation

* Trains Logistic Regression model
* Learns relationship between features and target

### Output

* Model successfully trained

---

## PART A SUMMARY

* Dataset loaded and explored
* Data cleaned and encoded
* Features selected
* Data split into train and test sets
* Features scaled
* Model trained

---

# PART B — Stretch Problem

## 1. Model Evaluation

### Code

```python
from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:", cm)
```

### Explanation

* Generates predictions on test data
* Accuracy measures overall correctness
* Confusion matrix provides detailed classification breakdown

### Output (Example)

```
Accuracy: 0.90
Confusion Matrix:
[[50  5]
 [ 3 22]]
```

---

## 2. Decision Boundary Visualization

### Code

```python
import matplotlib.pyplot as plt
import numpy as np

X_set, y_set = X_train, y_train

X1, X2 = np.meshgrid(
    np.arange(start=X_set[:, 0].min()-1, stop=X_set[:, 0].max()+1, step=0.01),
    np.arange(start=X_set[:, 1].min()-1, stop=X_set[:, 1].max()+1, step=0.01)
)

plt.contourf(
    X1, X2,
    model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.75
)

plt.scatter(X_set[:, 0], X_set[:, 1], c=y_set)
plt.title("Decision Boundary (Training Set)")
plt.xlabel("Age")
plt.ylabel("Estimated Salary")
plt.show()
```

### Explanation

* Creates a grid of values
* Predicts class for each grid point
* Visualizes decision regions

### Interpretation

* Clear separation → good model performance
* Overlap → misclassification present

---

## 3. Model Improvement (Different Splits)

### Code

```python
for test_size in [0.3, 0.25]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test Size {test_size}: Accuracy = {acc}")
```

### Explanation

* Evaluates model performance with different splits
* Checks model stability

### Output (Example)

```
Test Size 0.3: Accuracy = 0.89
Test Size 0.25: Accuracy = 0.91
```

---

## PART B SUMMARY

* Model evaluated using accuracy and confusion matrix
* Decision boundary visualized
* Model tested with different train-test splits
* Performance remains consistent

---

# PART C — Interview Ready Concepts

## Q1: What is Logistic Regression?

Logistic Regression is a supervised learning algorithm used for classification problems. It predicts probabilities using the sigmoid function and maps them to binary outcomes.

* Probability > 0.5 → Class 1
* Probability < 0.5 → Class 0

---

## Q2: Train-Test Split and Scaling

### Code

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### Explanation

* Train-test split ensures proper evaluation
* Scaling normalizes feature values

---

## Q3: Confusion Matrix

A confusion matrix evaluates classification performance:

| Actual \ Predicted | 0  | 1  |
| ------------------ | -- | -- |
| 0                  | TN | FP |
| 1                  | FN | TP |

### Explanation

* TP: Correct positive prediction
* TN: Correct negative prediction
* FP: Incorrect positive
* FN: Incorrect negative

Used to compute accuracy, precision, recall, and F1-score.

---

## PART C SUMMARY

* Logistic Regression is used for classification
* Train-test split prevents overfitting
* Scaling improves performance
* Confusion matrix gives detailed evaluation

---

# PART D — AI-Augmented Task

## Prompt Given

Explain Logistic Regression with Python example using sklearn on SUV dataset.

---

## AI Generated Code

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("Social_Network_Ads.csv")

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)
```

---

## Evaluation of AI Output

### Correct Aspects

* Proper libraries used
* Dataset loaded correctly
* Train-test split applied
* Scaling implemented
* Model training completed

### Issues Identified

* Missing `random_state` → results not reproducible
* Gender column not encoded
* No evaluation metrics (accuracy, confusion matrix)
* No visualization

---

## Final Verdict

* AI output is correct but incomplete
* Suitable as a starting point
* Needs preprocessing and evaluation improvements for real-world usage

---

# FINAL OVERALL SUMMARY

* Logistic Regression pipeline implemented end-to-end
* Data preprocessing and scaling handled properly
* Model evaluated using accuracy and confusion matrix
* Visualization used to understand decision boundaries
* Model robustness tested with different splits
* Key interview concepts covered
* AI-generated solution critically analyzed

---

# Conclusion

This assignment provides both practical and theoretical understanding of Logistic Regression. It covers the full workflow from data handling to evaluation and prepares for both real-world implementation and interview scenarios.
