import pandas as pd
import gradio as gr
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("cancer_data.csv")

X = df.drop(columns=['Cancer_Present'])
y = df['Cancer_Present']

nominal_cols = ['Gender','Tumor_Grade','Symptoms_Severity','Family_History','Smoking_History','Alcohol_Consumption','Exercise_Frequency']
numerical_cols = ['Age','Tumor_Size']

nominal_transformer = Pipeline([
    ('Imputation', SimpleImputer(strategy='most_frequent')),
    ('Encoding', OneHotEncoder(handle_unknown='ignore'))
])

numerical_transformer = Pipeline([
    ('Imputation', SimpleImputer(strategy='mean')),
    ('Scaling', StandardScaler())
])

preprocessing = ColumnTransformer([
    ('Nominal', nominal_transformer, nominal_cols),
    ('Numerical', numerical_transformer, numerical_cols)
])

model = Pipeline([
    ('Preprocessing', preprocessing),
    ('Algorithm', LogisticRegression())
])

model.fit(X, y)

def prediction(Age, Gender, Tumor_Size, Tumor_Grade, Symptoms_Severity, Family_History, Smoking_History, Alcohol_Consumption, Exercise_Frequency):
    input_data = pd.DataFrame([{
        'Age': Age,
        'Gender': Gender,
        'Tumor_Size': Tumor_Size,
        'Tumor_Grade': Tumor_Grade,
        'Symptoms_Severity': Symptoms_Severity,
        'Family_History': Family_History,
        'Smoking_History': Smoking_History,
        'Alcohol_Consumption': Alcohol_Consumption,
        'Exercise_Frequency': Exercise_Frequency
    }])
    result = model.predict(input_data)
    return "Cancer is Present" if result[0] == 1 else "Cancer is Absent"

iface = gr.Interface(
    fn=prediction,
    inputs=[
        gr.Number(label="Enter the Age"),
        gr.Dropdown(choices=["Male","Female"], label="Enter the Gender"),
        gr.Number(label="Enter the Tumor_Size"),
        gr.Dropdown(choices=["High","Low","Medium"], label="Enter the Tumor_Grade"),
        gr.Dropdown(choices=["Mild","Moderate","Severe"], label="Enter the Symptoms_Severity"),
        gr.Dropdown(choices=["Yes","No"], label="Enter the Family_History"),
        gr.Dropdown(choices=["Former Smoker","Current Smoker","Non-Smoker"], label="Enter the Smoking_History"),
        gr.Dropdown(choices=["Moderate","High","Low"], label="Enter the Alcohol_Consumption"),
        gr.Dropdown(choices=["Regularly","Rarely","Occasionally","Never"], label="Enter the Exercise_Frequency")
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Cancer Prediction using ML Pipeline"
)

iface.launch()
