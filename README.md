# Cancer-Prediction-ML-Pipeline
Cancer Prediction using ML Pipeline | Scikit-learn + Gradio | Compared KNN, Logistic Regression, Decision Tree, Random Forest

Predict cancer presence from patient data using an end-to-end Machine Learning Pipeline.

## Dataset
- 2,000 patient records
- Features: Age, Gender, Tumor Size, Tumor Grade, Symptoms Severity, Family History, Smoking History, Alcohol Consumption, Exercise Frequency
- Target: Cancer_Present (1 = Present, 0 = Absent)

## What I Built
- End-to-End ML Pipeline
- Preprocessing: SimpleImputer + OneHotEncoder + StandardScaler
- ColumnTransformer for Nominal + Numerical features
- Compared 4 Models: KNN, Logistic Regression, Decision Tree, Random Forest
- Train-Test Split: 80:20
- Gradio App for live prediction

## Best Model
- Logistic Regression performed best in comparison
- Focus was on clean, leakage-free Pipeline and fair model comparison

## Tech Stack
Python, Pandas, Scikit-learn, Gradio

## How to Run
pip install -r requirements.txt
python app.py
