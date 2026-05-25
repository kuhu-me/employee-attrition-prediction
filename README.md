# Employee Attrition Prediction using Machine Learning

## Overview
This project focuses on predicting employee attrition using Machine Learning techniques and HR analytics data. The objective of the system is to identify employees who are likely to leave the organization based on various factors such as age, salary, overtime, job satisfaction, working years, and work-life balance.

The project includes detailed Exploratory Data Analysis (EDA), statistical visualization, feature engineering, preprocessing pipelines, and implementation of multiple machine learning models to compare performance and improve prediction accuracy.

---

## Objectives
- Analyze employee-related data to understand attrition patterns
- Perform statistical and graphical analysis of HR data
- Build predictive machine learning models for attrition prediction
- Compare multiple models using evaluation metrics
- Improve model performance using feature engineering and hyperparameter tuning

---

## Dataset
The project uses HR analytics employee data containing features such as:

- Age
- Department
- Job Role
- Monthly Income
- Percent Salary Hike
- Total Working Years
- Overtime
- Job Satisfaction
- Work Life Balance
- Performance Rating
- Attrition Status

Target Variable:
- Attrition (Yes / No)

---

## Technologies Used

### Programming Language
- Python

### Libraries Used
- Pandas – Data manipulation and preprocessing
- NumPy – Numerical computations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Plotly – Interactive visualizations
- Scikit-learn – Machine learning models and preprocessing
- XGBoost – Gradient boosting model implementation

---

## Exploratory Data Analysis (EDA)
The project includes detailed data analysis and visualization such as:

- Univariate Analysis
- Bivariate Analysis
- Correlation Heatmaps
- Distribution Analysis
- Attrition vs Overtime
- Attrition vs Job Satisfaction
- Attrition vs Monthly Income
- Attrition vs Total Working Years
- Attrition vs Job Role
- Salary Hike Distribution
- Performance Rating Analysis

Various graphs including:
- Count Plots
- Histogram Plots
- Violin Plots
- Heatmaps
- Bar Charts

were created to understand employee behavior and attrition trends.

---

## Feature Engineering
Additional meaningful features were created to improve model performance, including:

- Fraction of years spent in current company
- Average tenure per company
- Recent promotion indicator
- Income per job level
- Distance bucket categorization
- Overtime indicator
- Overtime and job satisfaction interaction feature

---

## Machine Learning Models Implemented

### 1. Logistic Regression
Used as the baseline classification model for employee attrition prediction.

![model1](images/_model1.png)

### 2. Decision Tree Classifier
Implemented to analyze hierarchical decision-making patterns in employee attrition.

![model2](images/_model2.png)

### 3. Random Forest Classifier
Used ensemble learning to improve prediction performance and reduce overfitting.

![model3](images/_model3.png)

### 4. Tuned Random Forest Classifier
Implemented Extreme Gradient Boosting with hyperparameter tuning for improved accuracy and ROC-AUC performance.

![model4](images/_model4.png)

### 5. Tuned XGBoost Model
Applied feature engineering and hyperparameter optimization to achieve the best model performance.

![model5](images/_model5.png)
---

## Preprocessing Techniques
The following preprocessing techniques were applied:

- Missing value imputation
- One-hot encoding for categorical variables
- Feature scaling
- Feature transformation
- Train-test split
- Stratified cross validation
- Hyperparameter tuning using GridSearchCV

---

## Model Evaluation Metrics
Models were evaluated using:

- Accuracy Score
- ROC-AUC Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

---

## Results
- Multiple machine learning models were successfully trained and evaluated.
- XGBoost achieved the best overall performance among all models.

![model5](images/_model5.png)

- Feature engineering improved model prediction capability.
- Overtime, income, salary hike, and working years showed significant influence on employee attrition.

---

## Project Structure

```text
Employee-Attrition-Prediction/
│
├── data.csv
├── Employee_Attrition_Analysis.ipynb
├── README.md
├── requirements.txt
├── images/
└── _models_/

```

---

## Future Improvements
- SHAP Explainability Integration
- Deployment using Streamlit or Flask
- Real-time prediction dashboard
- Advanced ensemble learning models
- Deep Learning implementation

---

## Note

- Interactive Plotly graphs in the notebook may not render properly without downloading the project files and dataset. 
- For easier viewing, image versions of all plots are available in the `interactive_plots_plotly` folder, while detailed analysis can be viewed in the Jupyter Notebook.

---

## Conclusion
This project demonstrates the complete workflow of a Machine Learning pipeline including data analysis, preprocessing, feature engineering, model building, evaluation, and comparison. The system can help organizations identify employees at risk of attrition and support HR decision-making using predictive analytics.