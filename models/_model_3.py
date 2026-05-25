# IMPORTING LIBRARIES

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import  OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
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
    # interaction: OT * JobSatisfaction (if numeric)
    if "is_overtime" in X.columns and "JobSatisfaction" in X.columns:
        X["OT_x_jobSat"] = X["is_overtime"] * X["JobSatisfaction"]
    return X

# DATASET PREP

TARGET = "Attrition"
ID_COL = "EmployeeNumber"
TO_DROP = [ID_COL]

df=pd.read_csv('data.csv')
Y=df[TARGET].map({'Yes':1,'No':0})

df.drop([ID_COL,TARGET],axis=1,inplace=True)
df=add_features(df)
print("Loaded:", df.shape)

# SEPARATING CATEGORICAL AND NUMERICAL ROWS FOR PREPROCESSING PIPELINES

categorical_cols = ["BusinessTravel","Department","EducationField","Gender","JobRole","MaritalStatus","OverTime","distance_bucket"]
numeric_cols=[c for c in df.columns.to_list() if c not in categorical_cols]

print('CATEGORICAL', categorical_cols)
print( 'NUMERICAL',numeric_cols)

#NUMERICAL PREPROCESSING

numeric_preprocessing=Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',RobustScaler())
])

#CATEGORICAL PREPROCESSING

categorical_preprocessing=Pipeline([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor=ColumnTransformer([
    ('num',numeric_preprocessing,numeric_cols),
    ('cat',categorical_preprocessing,categorical_cols)
])

# RANDOM FOREST

RandomForestClassifier_model=RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    verbose=True,
    n_jobs=-1
)

final=Pipeline([
    ('prep',preprocessor),
    ('model',RandomForestClassifier_model)
],verbose=True)

X=df

X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,train_size=0.8,random_state=41
)

# METRICS
# 88,86

final.fit(X_train,Y_train)
Y_pred=final.predict(X_test)
Y_proba=final.predict_proba(X_test)[:,1]
accuracy=accuracy_score(Y_test,Y_pred)
classification_report_=classification_report(Y_test,Y_pred)
confusion_matrix_=confusion_matrix(Y_test,Y_pred)
auc = roc_auc_score(Y_test, Y_proba)

print('Accuracy',accuracy)
print("ROC AUC:", auc)
print('Classification Report:\n\t\t',classification_report_)
print('Confusion Matrix:\n',confusion_matrix_)