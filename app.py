from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model/cust_churn_model.pkl", "rb"))

# Load feature names
feature_names = pickle.load(open("model/feature_names.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Numeric Features
    SeniorCitizen = int(request.form["SeniorCitizen"])
    tenure = int(request.form["tenure"])
    MonthlyCharges = float(request.form["MonthlyCharges"])
    TotalCharges = float(request.form["TotalCharges"])

    # Original Data
    data = {
        "SeniorCitizen": [SeniorCitizen],
        "tenure": [tenure],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges],

        "gender": [request.form["gender"]],
        "Partner": [request.form["Partner"]],
        "Dependents": [request.form["Dependents"]],
        "PhoneService": [request.form["PhoneService"]],
        "MultipleLines": [request.form["MultipleLines"]],
        "InternetService": [request.form["InternetService"]],
        "OnlineSecurity": [request.form["OnlineSecurity"]],
        "OnlineBackup": [request.form["OnlineBackup"]],
        "DeviceProtection": [request.form["DeviceProtection"]],
        "TechSupport": [request.form["TechSupport"]],
        "StreamingTV": [request.form["StreamingTV"]],
        "StreamingMovies": [request.form["StreamingMovies"]],
        "Contract": [request.form["Contract"]],
        "PaperlessBilling": [request.form["PaperlessBilling"]],
        "PaymentMethod": [request.form["PaymentMethod"]]
    }

    df = pd.DataFrame(data)

    categorical_columns = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod"
    ]

    # Same encoding used during training
    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )

    # Add missing columns
    df = df.reindex(columns=feature_names, fill_value=0)

    prediction = model.predict(df)[0]

    if prediction == 1:
        result = "Customer is likely to Churn."
    else:
        result = "Customer is likely to Stay."

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)