# === Setup ===
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# For pretty plots
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("notebook", font_scale=1.1)

# === Load dataset ===
titanic = sns.load_dataset('titanic')

# === Basic EDA ===
print("Head:")
print(titanic.head(), end="\n\n")

print("Info:")
print(titanic.info(), end="\n\n")

print("Describe (numeric):")
print(titanic.describe(), end="\n\n")

print("Missing values:")
print(titanic.isna().sum().sort_values(ascending=False), end="\n\n")

# === Visualize distributions ===
fig, axes = plt.subplots(2, 2, figsize=(10,8))
sns.histplot(titanic['age'], kde=True, ax=axes[0,0])
axes[0,0].set_title("Age distribution")

sns.histplot(titanic['fare'], kde=True, ax=axes[0,1])
axes[0,1].set_title("Fare distribution")

sns.countplot(x='sex', data=titanic, ax=axes[1,0])
axes[1,0].set_title("Sex counts")

sns.countplot(x='class', data=titanic, ax=axes[1,1])
axes[1,1].set_title("Class counts")
plt.tight_layout()
plt.show()

# === Correlation with target (survived) ===
corr_df = titanic[['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']].copy()
print("Numeric correlation with survived:")
print(corr_df.corr()['survived'].sort_values(ascending=False), end="\n\n")

# === Remove duplicates if any ===
initial_shape = titanic.shape
titanic = titanic.drop_duplicates()
print(f"Removed duplicates: {initial_shape[0] - titanic.shape[0]} rows\n")

# === Drop irrelevant/redundant columns ===
cols_to_drop = ['deck', 'embark_town', 'alive', 'who']
titanic = titanic.drop(columns=[c for c in cols_to_drop if c in titanic.columns])
print("Columns after drop:", titanic.columns.tolist(), end="\n\n")

# === Feature engineering ===
titanic['FamilySize'] = titanic['sibsp'].fillna(0) + titanic['parch'].fillna(0) + 1
titanic['IsAlone'] = (titanic['FamilySize'] == 1).astype(int)

# === Feature lists ===
numeric_features = ['pclass', 'age', 'sibsp', 'parch', 'fare', 'FamilySize', 'IsAlone']
categorical_features = ['sex', 'embarked', 'class', 'adult_male', 'alone']
target = 'survived'

model_df = titanic[numeric_features + categorical_features + [target]].copy()
print("Modeling columns:")
print(model_df.columns.tolist(), end="\n\n")

# === Outlier removal ===
def remove_outliers_iqr(df, cols, k=1.5):
    mask = pd.Series([True] * len(df), index=df.index)
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        mask &= ((df[c].isna()) | ((df[c] >= lower) & (df[c] <= upper)))
    return df[mask]

before = model_df.shape[0]
model_df = remove_outliers_iqr(model_df, cols=['age', 'fare'], k=1.5)
after = model_df.shape[0]
print(f"Outlier removal (IQR) rows removed: {before - after}\n")

# Optional: log-transform fare
model_df['fare_log'] = np.log1p(model_df['fare'])
numeric_features.append('fare_log')

# === Preprocessor ===
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# === Train/test split ===
X = model_df.drop(columns=[target])
y = model_df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train/Test sizes:", X_train.shape, X_test.shape, end="\n\n")

# === Logistic Regression pipeline ===
logreg_clf = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('model', LogisticRegression(max_iter=500, solver='lbfgs'))
])
logreg_clf.fit(X_train, y_train)
y_pred_log = logreg_clf.predict(X_test)

# === KNN pipeline ===
knn_clf = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('model', KNeighborsClassifier(n_neighbors=5))
])
knn_clf.fit(X_train, y_train)
y_pred_knn = knn_clf.predict(X_test)

# === Evaluation function ===
def evaluate_model(name, y_true, y_pred):
    print(f"=== {name} Evaluation ===")
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred, digits=4))
    print()

evaluate_model("Logistic Regression", y_test, y_pred_log)
evaluate_model("K-Nearest Neighbors", y_test, y_pred_knn)

# === Model comparison ===
acc_log = accuracy_score(y_test, y_pred_log)
acc_knn = accuracy_score(y_test, y_pred_knn)

print("=== Model Comparison ===")
print(f"Logistic Regression Accuracy: {acc_log:.4f}")
print(f"KNN Accuracy: {acc_knn:.4f}")

if acc_log > acc_knn:
    print("Final choice: Logistic Regression (better accuracy)")
elif acc_knn > acc_log:
    print("Final choice: KNN (better accuracy)")
else:
    print("Final choice: Tie — consider cross-validation or tuning.")

# === Cross-validation ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
log_cv_scores = cross_val_score(logreg_clf, X, y, cv=cv, scoring='accuracy')
knn_cv_scores = cross_val_score(knn_clf, X, y, cv=cv, scoring='accuracy')

print("\n=== Cross-Validation (5-fold) ===")
print(f"Logistic Regression CV Acc: {log_cv_scores.mean():.4f} ± {log_cv_scores.std():.4f}")
print(f"KNN CV Acc: {knn_cv_scores.mean():.4f} ± {knn_cv_scores.std():.4f}")

print("\nEnd of analysis.")
