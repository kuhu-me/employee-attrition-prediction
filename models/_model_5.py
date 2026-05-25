# IMPORT ALL LIBRARIES

from statistics import median
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import  OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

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

TARGET = "Attrition"
ID_COL = "EmployeeNumber"
TO_DROP = [ID_COL]

df=pd.read_csv('data.csv')
Y = df[TARGET].map({'Yes':1,'No':0}).astype(int)
df=add_features(df)
df.drop([ID_COL,TARGET],axis=1,inplace=True)

print("Loaded:", df.shape)

# SEPARATING CATEGORICAL AND NUMERICAL ROWS FOR PREPROCESSING PIPELINES

categorical_cols = ["BusinessTravel","Department","EducationField","Gender","JobRole","MaritalStatus","OverTime","distance_bucket"]
numeric_cols=[c for c in df.columns.to_list() if c not in categorical_cols]
print('CATEGORICAL', categorical_cols)
print( 'NUMERICAL',numeric_cols)
numeric_preprocessing=Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
])

# PREPROCESSING

categorical_preprocessing=Pipeline([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))
])

preprocessor=ColumnTransformer([
    ('num',numeric_preprocessing,numeric_cols),
    ('cat',categorical_preprocessing,categorical_cols)
],sparse_threshold=0)

scale_pose=(
    Y.value_counts()[0]/Y.value_counts()[1]
)

# XGBOOST IS BEING USED AS THE MODEL

XGBClassifier_model=XGBClassifier(
    objective='binary:logistic',

    booster='gbtree',

    random_state=42,

    eval_metric='auc',

    scale_pos_weight=scale_pose,

    n_jobs=-1)

# PARAMETERS FOR HYPERPARAMETER TUNING WITH THE HELP OF GRID SEARCH CV

my_estimators={
    'model__n_estimators':[100,200,500],
    'model__max_depth':[10,12,13],
    'model__learning_rate':[0.01,0.05,0.1],
    'model__subsample':[0.8,1.0],
    'model__colsample_bytree':[1.0]
}

final=Pipeline([
    ('prep',preprocessor),
    ('model',XGBClassifier_model)
])

# IF SHOWING ERROR AttributeError: 'SingleBatchInternalIter' object has no attribute '_temporary_data' TRY MAKING n_jobs=1

model=GridSearchCV(
    estimator=final,
    param_grid=my_estimators,
    cv=5,
    scoring='roc_auc_ovr',
    verbose=1,
    n_jobs=-1
)

X=df
X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,train_size=0.8,random_state=42,stratify=Y
)
model.fit(X_train,Y_train)
Y_pred=model.predict(X_test)

# METRICS
# 85,78

Y_proba=model.predict_proba(X_test)[:,1]
accuracy=accuracy_score(Y_test,Y_pred)
roc_auc_score_=roc_auc_score(Y_test,Y_proba)
classification_report_=classification_report(Y_test,Y_pred)
confusion_matrix_=confusion_matrix(Y_test,Y_pred)

print('Accuracy',accuracy)
print("ROC AUC:", roc_auc_score_)
print('Classification Report:\n\t\t',classification_report_)
print('Confusion Matrix:\n',confusion_matrix_)

