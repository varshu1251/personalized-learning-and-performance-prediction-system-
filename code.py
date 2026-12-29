# Importing required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
print("Libraries imported successfully!")
# Load the CSV file
df = pd.read_csv("StudentPerfomanceFactors.csv")
# Display dataset information
print("Dataset loaded successfully!")
df
# Show first 5 rows
df.head()
# Display last 5 rows
df.tail()
# Display all column names
print("Column Names:")
print(df.columns)
# Check data types of all columns
df.info()
# Check for null values
print("Null values in each column:")
print(df.isnull().sum())
# Remove rows containing null values
df = df.dropna()
print("Dataset shape after removing null values:", df.shape)
# Check duplicate records
print("Number of duplicate rows:", df.duplicated().sum())
# Remove duplicate records

df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)
# Statistical summary of numerical columns

df.describe()
# Check unique topics

print("Topics:")
print(df["Topic"].unique())
# Plot histograms for numerical columns

numerical_columns = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Sleep_Hours",
    "Exam_Score"
]

for col in numerical_columns:
    plt.figure(figsize=(7, 4))
    plt.hist(df[col], bins=20)
    plt.title("Distribution of " + col)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()
# Check for outliers using boxplots

for col in numerical_columns:
    plt.figure(figsize=(7, 4))
    plt.boxplot(df[col])
    plt.title("Boxplot of " + col)
    plt.ylabel(col)
    plt.show()
# Remove outliers using IQR method

for col in numerical_columns:
    
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    
    IQR = Q3 - Q1
    
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    
    df = df[
        (df[col] >= lower_limit) &
        (df[col] <= upper_limit)
    ]

print("Outliers removed successfully!")
print("Dataset shape after removing outliers:", df.shape)
# Check outliers again after removing them

for col in numerical_columns:
    
    plt.figure(figsize=(7, 4))
    
    plt.boxplot(df[col])
    
    plt.title("Boxplot after removing outliers - " + col)
    plt.ylabel(col)
    
    plt.show()
# Correlation analysis

plt.figure(figsize=(10, 6))

sns.heatmap(
    df[numerical_columns].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.show()
# Separate input features and target column

X = df.drop("Exam_Score", axis=1)

y = df["Exam_Score"]

print("Input features:")
print(X.columns)

print("\nTarget column:")
print("Exam_Score")
# Define categorical columns

categorical_columns = [
    "Subject",
    "Topic",
    "Access_to_Resources"
]

# Define numerical columns

numerical_columns = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Sleep_Hours"
]

print("Categorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)
# Feature Engineering

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

print("Feature engineering completed!")
# Splitting the dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
# Model Selection

model = LinearRegression()

print("Model selected: Linear Regression")
# Create preprocessing and Linear Regression pipeline

from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

print("Pipeline created successfully!")
# Model Training

pipeline.fit(X_train, y_train)

print("Linear Regression model trained successfully!")
# Predict training and testing values

y_train_pred = pipeline.predict(X_train)

y_test_pred = pipeline.predict(X_test)

print("Predictions generated successfully!")
# Model Evaluation

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# R2 Score

train_r2 = r2_score(y_train, y_train_pred)

test_r2 = r2_score(y_test, y_test_pred)


# MAE

train_mae = mean_absolute_error(
    y_train,
    y_train_pred
)

test_mae = mean_absolute_error(
    y_test,
    y_test_pred
)


# RMSE

train_rmse = np.sqrt(
    mean_squared_error(
        y_train,
        y_train_pred
    )
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_test_pred
    )
)


print("========== MODEL EVALUATION ==========")

print("Training R2 Score :", round(train_r2, 4))
print("Testing R2 Score  :", round(test_r2, 4))

print()

print("Training MAE :", round(train_mae, 4))
print("Testing MAE  :", round(test_mae, 4))

print()

print("Training RMSE :", round(train_rmse, 4))
print("Testing RMSE  :", round(test_rmse, 4))
# Compare actual and predicted scores

comparison = pd.DataFrame({
    "Actual Score": y_test.values,
    "Predicted Score": y_test_pred
})

comparison.head(10)
# Plot actual vs predicted scores

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_test_pred
)

plt.xlabel("Actual Exam Score")

plt.ylabel("Predicted Exam Score")

plt.title("Actual vs Predicted Exam Scores")

plt.show()
# Calculate prediction errors

errors = y_test - y_test_pred

plt.figure(figsize=(8, 5))

plt.hist(errors, bins=20)

plt.xlabel("Prediction Error")

plt.ylabel("Frequency")

plt.title("Distribution of Prediction Errors")

plt.show()
# Save the trained Linear Regression model

import joblib

joblib.dump(
    pipeline,
    "student_performance_linear_regression.pkl"
)

print("Model saved successfully!")
# Predict exam score for a new student

new_student = pd.DataFrame({
    "Subject": ["Python"],
    "Topic": ["Functions"],
    "Hours_Studied": [20],
    "Attendance": [90],
    "Previous_Scores": [80],
    "Sleep_Hours": [7],
    "Access_to_Resources": ["High"]
})

predicted_score = pipeline.predict(new_student)[0]

print(
    "Predicted Exam Score:",
    round(predicted_score, 2)
)
# Determine student performance category

score = predicted_score

if score >= 90:
    performance = "Excellent"

elif score >= 75:
    performance = "Very Good"

elif score >= 60:
    performance = "Good"

elif score >= 50:
    performance = "Average"

else:
    performance = "Needs Improvement"


print("Predicted Exam Score:", round(score, 2))

print("Performance:", performance)
# Personalized Recommendation

def generate_recommendation(
    predicted_score,
    subject,
    topic,
    hours_studied,
    attendance,
    previous_score,
    sleep_hours,
    access_to_resources
):
    
    recommendations = []

    # Recommendation based on predicted score
    if predicted_score < 50:
        recommendations.append("Follow a focused study plan and revise regularly.")
    elif predicted_score < 70:
        recommendations.append("Increase your practice and revision time.")
    elif predicted_score < 85:
        recommendations.append("Continue regular practice to improve your score.")
    else:
        recommendations.append("Excellent performance. Maintain your current study strategy.")

    # Recommendation based on study hours
    if hours_studied < 5:
        recommendations.append("Increase your daily study time.")

    # Recommendation based on attendance
    if attendance < 75:
        recommendations.append("Improve your attendance and try to maintain it above 75%.")

    # Recommendation based on sleep
    if sleep_hours < 6:
        recommendations.append("Get at least 6–8 hours of sleep for better concentration.")

    # Topic-specific recommendation
    recommendations.append(f"Practice more questions from {topic} in {subject}.")

    # Return only maximum 3 recommendations
    return recommendations[:3]
# ============================================
# Student Performance Prediction Frontend
# ============================================

import tkinter as tk
from tkinter import ttk


# --------------------------------------------
# Create Main Window
# --------------------------------------------

root = tk.Tk()

root.title("Student Performance Prediction")
root.geometry("600x700")
root.resizable(False, False)


# --------------------------------------------
# Prediction Function
# --------------------------------------------

def predict_score():

    try:

        # Get input values
        subject = subject_var.get()
        topic = topic_var.get()
        hours_studied = float(hours_entry.get())
        attendance = float(attendance_entry.get())
        previous_score = float(previous_score_entry.get())
        sleep_hours = float(sleep_entry.get())
        access_to_resources = resources_var.get()

        # Check selections
        if subject == "" or topic == "" or access_to_resources == "":
            score_label.config(text="Please fill all fields")
            return

        # Create input dataframe
        input_data = pd.DataFrame({
            "Subject": [subject],
            "Topic": [topic],
            "Hours_Studied": [hours_studied],
            "Attendance": [attendance],
            "Previous_Scores": [previous_score],
            "Sleep_Hours": [sleep_hours],
            "Access_to_Resources": [access_to_resources]
        })

        # Predict score
        predicted_score = pipeline.predict(input_data)[0]

        # Keep score between 0 and 100
        predicted_score = max(0, min(100, predicted_score))

        # Performance category
        if predicted_score >= 90:
            performance = "Excellent"
        elif predicted_score >= 75:
            performance = "Very Good"
        elif predicted_score >= 60:
            performance = "Good"
        elif predicted_score >= 50:
            performance = "Average"
        else:
            performance = "Needs Improvement"

        # Generate recommendations
        recommendations = generate_recommendation(
            predicted_score,
            subject,
            topic,
            hours_studied,
            attendance,
            previous_score,
            sleep_hours,
            access_to_resources
        )

        # Show maximum 3 recommendations
        recommendations = recommendations[:3]

        # Display score
        score_label.config(
            text=f"Predicted Exam Score: {predicted_score:.2f}"
        )

        # Display performance
        performance_label.config(
            text=f"Performance: {performance}"
        )

        # Clear old recommendations
        recommendation_text.delete("1.0", tk.END)

        # Display recommendations
        for i, recommendation in enumerate(recommendations, 1):
            recommendation_text.insert(
                tk.END,
                f"{i}. {recommendation}\n\n"
            )

    except ValueError:

        score_label.config(
            text="Please enter valid numeric values."
        )


# --------------------------------------------
# Clear Function
# --------------------------------------------

def clear_fields():

    subject_var.set("")
    topic_var.set("")
    resources_var.set("")

    hours_entry.delete(0, tk.END)
    attendance_entry.delete(0, tk.END)
    previous_score_entry.delete(0, tk.END)
    sleep_entry.delete(0, tk.END)

    score_label.config(
        text="Predicted Exam Score:"
    )

    performance_label.config(
        text="Performance:"
    )

    recommendation_text.delete(
        "1.0",
        tk.END
    )


# --------------------------------------------
# Title
# --------------------------------------------

title_label = tk.Label(
    root,
    text="Student Performance Predictor",
    font=("Arial", 20, "bold")
)

title_label.pack(pady=15)


# --------------------------------------------
# Description
# --------------------------------------------

description_label = tk.Label(
    root,
    text="Enter student details to predict exam score",
    font=("Arial", 10)
)

description_label.pack(pady=2)


# --------------------------------------------
# Input Frame
# --------------------------------------------

frame = tk.Frame(root)

frame.pack(pady=10)


# Subject

tk.Label(
    frame,
    text="Subject:",
    font=("Arial", 11)
).grid(row=0, column=0, padx=8, pady=6, sticky="w")

subject_var = tk.StringVar()

subject_dropdown = ttk.Combobox(
    frame,
    textvariable=subject_var,
    values=[
        "Python",
        "Machine Learning",
        "Mathematics",
        "Data Science",
        "Deep Learning"
    ],
    state="readonly",
    width=25
)

subject_dropdown.grid(row=0, column=1)


# Topic

tk.Label(
    frame,
    text="Topic:",
    font=("Arial", 11)
).grid(row=1, column=0, padx=8, pady=6, sticky="w")

topic_var = tk.StringVar()

topic_dropdown = ttk.Combobox(
    frame,
    textvariable=topic_var,
    values=[
        "Variables",
        "Data Types",
        "Functions",
        "Loops",
        "Object Oriented Programming",
        "Linear Regression",
        "Classification",
        "Decision Trees",
        "Random Forest",
        "Model Evaluation",
        "Algebra",
        "Calculus",
        "Probability",
        "Statistics",
        "Matrices",
        "Data Cleaning",
        "Data Visualization",
        "Feature Engineering",
        "Data Preprocessing",
        "Neural Networks",
        "CNN",
        "RNN",
        "LSTM",
        "Optimization"
    ],
    state="readonly",
    width=25
)

topic_dropdown.grid(row=1, column=1)


# Hours Studied

tk.Label(
    frame,
    text="Hours Studied:",
    font=("Arial", 11)
).grid(row=2, column=0, padx=8, pady=6, sticky="w")

hours_entry = tk.Entry(
    frame,
    width=28
)

hours_entry.grid(row=2, column=1)


# Attendance

tk.Label(
    frame,
    text="Attendance (%):",
    font=("Arial", 11)
).grid(row=3, column=0, padx=8, pady=6, sticky="w")

attendance_entry = tk.Entry(
    frame,
    width=28
)

attendance_entry.grid(row=3, column=1)


# Resources

tk.Label(
    frame,
    text="Access to Resources:",
    font=("Arial", 11)
).grid(row=4, column=0, padx=8, pady=6, sticky="w")

resources_var = tk.StringVar()

resources_dropdown = ttk.Combobox(
    frame,
    textvariable=resources_var,
    values=["Low", "Medium", "High"],
    state="readonly",
    width=25
)

resources_dropdown.grid(row=4, column=1)


# Sleep Hours

tk.Label(
    frame,
    text="Sleep Hours:",
    font=("Arial", 11)
).grid(row=5, column=0, padx=8, pady=6, sticky="w")

sleep_entry = tk.Entry(
    frame,
    width=28
)

sleep_entry.grid(row=5, column=1)


# Previous Score

tk.Label(
    frame,
    text="Previous Score:",
    font=("Arial", 11)
).grid(row=6, column=0, padx=8, pady=6, sticky="w")

previous_score_entry = tk.Entry(
    frame,
    width=28
)

previous_score_entry.grid(row=6, column=1)


# --------------------------------------------
# Predict Button
# --------------------------------------------

predict_button = tk.Button(
    root,
    text="PREDICT EXAM SCORE",
    font=("Arial", 12, "bold"),
    command=predict_score,
    width=22,
    height=1
)

predict_button.pack(pady=8)


# --------------------------------------------
# Score Output
# --------------------------------------------

score_label = tk.Label(
    root,
    text="Predicted Exam Score:",
    font=("Arial", 15, "bold")
)

score_label.pack(pady=2)


# --------------------------------------------
# Performance Output
# --------------------------------------------

performance_label = tk.Label(
    root,
    text="Performance:",
    font=("Arial", 15, "bold")
)

performance_label.pack(pady=2)


# --------------------------------------------
# Recommendation Heading
# --------------------------------------------

recommendation_heading = tk.Label(
    root,
    text="Personalized Recommendations",
    font=("Arial", 14, "bold")
)

recommendation_heading.pack(pady=5)


# --------------------------------------------
# Recommendation Box
# --------------------------------------------

recommendation_text = tk.Text(
    root,
    height=4,
    width=60,
    font=("Arial", 10),
    wrap="word"
)

recommendation_text.pack(pady=2)


# --------------------------------------------
# Clear Button
# --------------------------------------------

clear_button = tk.Button(
    root,
    text="CLEAR",
    font=("Arial", 11),
    command=clear_fields,
    width=10
)

clear_button.pack(pady=8)


# --------------------------------------------
# Start Application
# --------------------------------------------

root.mainloop()
    
