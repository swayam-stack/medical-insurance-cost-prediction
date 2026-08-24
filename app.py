from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ==================================================
# LOAD MODEL AND FEATURE COLUMNS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "model", "insurance_model.pkl")
)

feature_columns = joblib.load(
    os.path.join(BASE_DIR, "model", "feature_columns.pkl")
)

# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==================================================
# PREDICTION
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    # ----------------------------------------------
    # Personal information
    # ----------------------------------------------

    name = request.form["name"]
    email = request.form["email"]
    phone = request.form["phone"]


    # ----------------------------------------------
    # Demographic information
    # ----------------------------------------------

    age = int(request.form["age"])

    gender = request.form["gender"]

    height_cm = float(
        request.form["height_cm"]
    )

    weight_kg = float(
        request.form["weight_kg"]
    )


    # ----------------------------------------------
    # Calculate BMI
    # ----------------------------------------------

    height_m = height_cm / 100

    bmi = weight_kg / (height_m ** 2)

    bmi = round(bmi, 1)


    # ----------------------------------------------
    # Lifestyle information
    # ----------------------------------------------

    smoking_status = request.form[
        "smoking_status"
    ]

    alcohol_consumption = request.form[
        "alcohol_consumption"
    ]

    exercise_level = request.form[
        "exercise_level"
    ]


    # ----------------------------------------------
    # Medical information
    # ----------------------------------------------

    blood_pressure = request.form[
        "blood_pressure"
    ]

    cholesterol = request.form[
        "cholesterol"
    ]

    diabetes = request.form[
        "diabetes"
    ]

    pre_existing_condition = request.form[
        "pre_existing_condition"
    ]

    hospitalizations = int(
        request.form["hospitalizations"]
    )

    previous_claims = int(
        request.form["previous_claims"]
    )

    family_medical_history = request.form[
    "family_medical_history"
    ]

    occupation = request.form[
        "occupation"
    ]


    # ==================================================
    # CREATE INPUT DATAFRAME
    # ==================================================

    input_data = pd.DataFrame([{

        "age": age,

        "height_cm": height_cm,

        "weight_kg": weight_kg,

        "bmi": bmi,

        "hospitalizations": hospitalizations,

        "previous_claims": previous_claims,

        "family_medical_history":
            family_medical_history,

        "gender": gender,

        "smoking_status":
            smoking_status,

        "alcohol_consumption":
            alcohol_consumption,

        "exercise_level":
            exercise_level,

        "blood_pressure":
            blood_pressure,

        "cholesterol":
            cholesterol,

        "diabetes":
            diabetes,

        "pre_existing_condition":
            pre_existing_condition,

        "occupation":
            occupation

    }])


    # ==================================================
    # ONE-HOT ENCODING
    # ==================================================

    input_data = pd.get_dummies(
        input_data,
        drop_first=True
    )


    # ==================================================
    # MATCH TRAINING FEATURES
    # ==================================================

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # ==================================================
    # MAKE PREDICTION
    # ==================================================

    prediction = model.predict(
        input_data
    )[0]

    prediction = round(
        float(prediction),
        2
    )


    # ==================================================
    # MONTHLY AND QUARTERLY EQUIVALENTS
    # ==================================================

    monthly_prediction = round(
        prediction / 12,
        2
    )

    quarterly_prediction = round(
        prediction / 4,
        2
    )


    # ==================================================
    # SHOW RESULT PAGE
    # ==================================================

    return render_template(
        "result.html",

        name=name,
        email=email,
        phone=phone,

        age=age,
        gender=gender,
        height_cm=height_cm,
        weight_kg=weight_kg,
        bmi=bmi,

        smoking_status=smoking_status,
        alcohol_consumption=alcohol_consumption,
        exercise_level=exercise_level,

        blood_pressure=blood_pressure,
        cholesterol=cholesterol,
        diabetes=diabetes,

        pre_existing_condition=
            pre_existing_condition,

        hospitalizations=
            hospitalizations,

        previous_claims=
            previous_claims,

        family_medical_history=family_medical_history,

        occupation=occupation,

        prediction=
            f"{prediction:,.2f}",

        monthly_prediction=
            monthly_prediction,

        quarterly_prediction=
            quarterly_prediction
    )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )