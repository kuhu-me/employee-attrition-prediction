# IMPORT LIBRARIES

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_auc_score

# FEATURE ENGINEERING

def add_features(X):
    X = X.copy()
    if "YearsAtCompany" in X.columns and "TotalWorkingYears" in X.columns:
        X["fraction_in_company"] = X["YearsAtCompany"] / (X["TotalWorkingYears"].replace(0, np.nan) + 1e-6)
    if "TotalWorkingYears" in X.columns and "NumCompaniesWorked" in X.columns:
        X["avg_tenure_per_company"] = X["TotalWorkingYears"] / (X["NumCompaniesWorked"] + 1)
    if "YearsSinceLastPromotion" in X.columns:
        X["recent_promotion"] = (X["YearsSinceLastPromotion"] <= 1).astype(int)
    if "MonthlyIncome" in X.columns and "JobLevel" in X.columns:
        X["income_per_level"] = X["MonthlyIncome"] / (X["JobLevel"] + 1e-6)
    if "DistanceFromHome" in X.columns:
        X["distance_bucket"] = pd.cut(X["DistanceFromHome"], bins=[-1,5,15,1000], labels=["near","mid","far"])
    if "OverTime" in X.columns:
        X["is_overtime"] = X["OverTime"].map({"Yes":1,"No":0}).fillna(0)
    if "is_overtime" in X.columns and "JobSatisfaction" in X.columns:
        X["OT_x_jobSat"] = X["is_overtime"] * X["JobSatisfaction"]
    return X

#PREPARE DATA

TARGET = "Attrition"                    # expects 'Yes'/'No' or 1/0
ID_COL = "EmployeeNumber"
TO_DROP = [ID_COL]

df=pd.read_csv("data.csv")
df[TARGET]=df[TARGET].map({'Yes':1,'No':0})

df=add_features(df)
Y=df[TARGET]
df.drop([ID_COL,TARGET],axis=1,inplace=True)

print("Loaded:", df.shape)

# SEPARATING CATEGORICAL AND NUMERICAL ROWS FOR PREPROCESSING PIPELINES

categorical_columns = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime", "distance_bucket"]
numeric_cols=[c for c in df.columns.to_list() if c not in categorical_columns]

print('CATEGORICAL', categorical_columns)
print( 'NUMERICAL',numeric_cols)

# NUMERICAL PIPELINE

numeric_pipeline=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])

# CATEGORICAL PIPELINE

categorical_pipeline=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_columns)
])

# LOGISTIC REGRESSION

logistic_reg_model=LogisticRegression(
    class_weight='balanced',
    max_iter=2000,
    random_state=42,
    verbose=True

)

pipeline= Pipeline([
    ('prep',preprocessor),
    ('model',logistic_reg_model)
],verbose=True)

X=df

#TRAIN TEST SPLITTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=42
)

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:,1]
auc = roc_auc_score(y_test, y_proba)

#METRICS
# 74,79

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", auc)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))





