import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import numpy as np

# --- 1. Data Loading and Preparation ---
print("Loading and preparing data...")

try:
    df = pd.read_csv('National_Stock_Exchange_of_India_Ltd.csv')
except FileNotFoundError:
    print("Error: 'National_Stock_Exchange_of_India_Ltd.csv' not found.")
    print("Please make sure the CSV file is in the same directory as this script.")
    exit()

columns_to_use = ['Open', 'High', 'Low', 'LTP']
df_model = df[columns_to_use].copy()

# --- 2. Data Cleaning ---
print("Cleaning data...")
def clean_price_data(price):
    if isinstance(price, str):
        price = price.replace(',', '')
    return pd.to_numeric(price, errors='coerce')

for col in columns_to_use:
    df_model[col] = df_model[col].apply(clean_price_data)

df_model.dropna(inplace=True)
df_model = df_model[(df_model > 0).all(axis=1)]

# --- 3. Log Transformation of ALL Features ---
print("Applying log transformation to all price features...")
for col in columns_to_use:
    df_model[col] = np.log1p(df_model[col])

# --- 4. Feature Engineering and Data Splitting ---
print("Splitting data into training and testing sets...")
X = df_model[['Open', 'High', 'Low']]
y = df_model['LTP']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training with a very small dataset of {X_train.shape[0]} samples.")


# --- 5. Model Training with Linear Regression ---
print("Training with a simple and robust LinearRegression model...")

# For a tiny dataset, a simple Linear model is the most reliable to prevent collapse.
model = LinearRegression(n_jobs=-1)
model.fit(X_train, y_train)

print("Model training complete.")

# --- 6. Model Evaluation ---
print("\n--- Model Evaluation ---")
y_pred_log = model.predict(X_test)
y_pred_actual = np.expm1(y_pred_log)
y_test_actual = np.expm1(y_test)

mae = mean_absolute_error(y_test_actual, y_pred_actual)
mse = mean_squared_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_actual, y_pred_actual)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R-squared (R²): {r2:.4f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print("------------------------\n")

# --- 7. Saving the Model ---
model_filename = 'stock_price_predictor.pkl'
print(f"Saving the trained model to '{model_filename}'...")
with open(model_filename, 'wb') as file:
    pickle.dump(model, file)

print("Model saved successfully.")

# Save data for the app
original_df = df[columns_to_use].copy()
for col in columns_to_use:
    original_df[col] = original_df[col].apply(clean_price_data)
original_df.dropna(inplace=True)
original_df = original_df[(original_df > 0).all(axis=1)]
original_df.to_csv('cleaned_stock_data.csv', index=False)

test_results = pd.DataFrame({
    'Open': np.expm1(X_test['Open']),
    'High': np.expm1(X_test['High']),
    'Low': np.expm1(X_test['Low']),
    'Actual': y_test_actual,
    'Predicted': y_pred_actual
})
test_results.to_csv('test_predictions.csv', index=False)

print("Cleaned data and test predictions have been saved.")
print("\nScript finished. You can now run the Streamlit app.")

