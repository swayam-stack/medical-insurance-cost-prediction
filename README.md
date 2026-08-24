# Medical Insurance Cost Prediction

A Machine Learning project that predicts annual medical insurance costs based on demographic, lifestyle, and medical-related features.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- Joblib
- Matplotlib
- Seaborn

## Machine Learning

The project uses Linear Regression to predict insurance costs.

### Workflow

Dataset
↓
Data Preprocessing
↓
Categorical Encoding
↓
Train/Test Split
↓
Linear Regression
↓
Model Evaluation
↓
Save Model
↓
Flask Web Application
↓
Insurance Cost Prediction

## Features

The dataset includes demographic, physical, lifestyle, medical, family-history, occupation, and previous-claim information.

BMI is calculated from height and weight in the application.

## Project Structure

```text
dataset/     → Dataset
ml/          → ML training notebook
model/       → Saved model and feature columns
templates/   → HTML pages
static/      → CSS
app.py       → Flask application