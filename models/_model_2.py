# IMPORT LIBRARIES

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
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

# PREPARE DATA

TARGET='Attrition'
ID_COL="EmployeeNumber"
df=pd.read_csv('data.csv')
Y=df[TARGET]

df.drop([ID_COL,TARGET],axis=1,inplace=True)
df=add_features(df)
print("Loaded:", df.shape)

# SEPARATING CATEGORICAL AND NUMERICAL ROWS FOR PREPROCESSING PIPELINES

categorical_cols = ["BusinessTravel","Department","EducationField","Gender","JobRole","MaritalStatus","OverTime","distance_bucket"]
numeric_cols=[c for c in df.columns.tolist() if c not in categorical_cols]

print('CATEGORICAL', categorical_cols)
print( 'NUMERICAL',numeric_cols)

# NUMERICAL PIPELINE

numeric_pipeline=Pipeline([
    ('imputer',KNNImputer(n_neighbors=3)),
    ('scaler',StandardScaler())

])

# CATEGORICAL PIPELINE

categorical_pipeline=Pipeline([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(sparse_output=False))
])

# COMBINING TRANSFORMERS

preprocessor=ColumnTransformer([
    ('num',numeric_pipeline,numeric_cols),
    ('cat',categorical_pipeline,categorical_cols)

],sparse_threshold=0)

# USING DECISION TREES

DecisionTreeClassifier_model=DecisionTreeClassifier(
    max_depth=13,
    random_state=42,
    class_weight='balanced',

)

final=Pipeline([
    ('prep',preprocessor),
    ('model',DecisionTreeClassifier_model)
],verbose=True)

X=df

# TRAIN TEST SPLITTING OF DATA

X_train,X_test,y_train,y_test=train_test_split(
    X,Y,test_size=0.2,random_state=42
)


final.fit(X_train,y_train)
y_pred=final.predict(X_test)
y_proba = final.predict_proba(X_test)[:,1]
accuracy=accuracy_score(y_test,y_pred)
auc = roc_auc_score(y_test, y_proba)

# METRICS
# ACC-80,ROC AUC-60

print('Accuracy:\n',accuracy)
print("ROC AUC:", auc)
classification_report_=classification_report(y_test,y_pred)
print('Classification Report:\n\t\t',classification_report_)
confusion_matrix_=confusion_matrix(y_test,y_pred)
print('Confusion Matrix:\n',confusion_matrix_)

