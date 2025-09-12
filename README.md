Stock Price Predictor
Author: K. Reddy Rahul

Overview
This project provides a machine learning solution to predict a stock's closing price (LTP) using its open, high, and low values. It features a Python script (model_training.py) for data processing and model training, and an interactive web app (app.py) built with Streamlit for real-time predictions.

How It Works
The process begins by cleaning the raw CSV data, converting all price formats to numeric types. To handle the wide variance in stock prices, a logarithmic transformation (numpy.log1p) is applied to all price features. This crucial step allows the model to learn stable, percentage-based relationships between prices. A robust Linear Regression model is then trained on this transformed data—a choice made specifically to prevent "model collapse" given the small dataset. The Streamlit app takes user inputs, applies the same transformations, gets a prediction, and converts it back to a readable price in rupees.

Tech Stack & How to Run
The project is built with Python, using Pandas for data handling, Scikit-learn for the LinearRegression model, NumPy for transformations, and Streamlit for the web interface.

To run it locally:

Place all project files in one directory.

Install dependencies: pip install -r requirements.txt

Train the model: python model_training.py

Launch the app: streamlit run app.py
