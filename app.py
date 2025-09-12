import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go
import numpy as np

# --- Configuration ---
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# --- Load Model and Data ---
@st.cache_data
def load_data_and_model():
    """Loads the trained model, cleaned data, and test predictions."""
    try:
        # Load the regression model
        with open('stock_price_predictor.pkl', 'rb') as file:
            model = pickle.load(file)

        # Load the datasets
        full_data = pd.read_csv('cleaned_stock_data.csv')
        predictions_data = pd.read_csv('test_predictions.csv')

        return model, full_data, predictions_data
    except FileNotFoundError:
        return None, None, None

model, full_data, predictions_data = load_data_and_model()

# --- UI and Logic ---
st.title("📈 Advanced Stock Price Predictor")
st.markdown("A `RandomForestRegressor` model to predict the **Close Price** based on **Open, High, and Low Prices**.")

if model is None:
    st.error(
        "**Model files not found.** Please run the `model_training.py` script first to generate the necessary files."
    )
else:
    # --- Prediction Section ---
    st.header("🔮 Make a Prediction")
    st.markdown("Enter the stock's price data for the day to get a prediction.")

    # Create columns for user inputs
    col1, col2, col3 = st.columns(3)

    with col1:
        open_price_input = st.number_input(
            "Enter the Open Price:",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            value=full_data['Open'].mean() # Default to mean for a realistic start
        )
    with col2:
        high_price_input = st.number_input(
            "Enter the High Price:",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            value=full_data['High'].mean()
        )
    with col3:
        low_price_input = st.number_input(
            "Enter the Low Price:",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            value=full_data['Low'].mean()
        )

    # Prediction button and result display
    if st.button("Predict Close Price", type="primary", use_container_width=True):
        if high_price_input < low_price_input or open_price_input > high_price_input or open_price_input < low_price_input:
            st.warning("Please ensure that 'High' is the highest value and 'Low' is the lowest.")
        else:
            # Prepare input for prediction in the correct order: Open, High, Low
            input_data = np.array([[open_price_input, high_price_input, low_price_input]])
            # Predict the close price
            predicted_price = model.predict(input_data)
            st.metric(
                label="Predicted Close Price (LTP)",
                value=f"₹{predicted_price[0]:,.2f}"
            )

    st.divider()

    # --- Visualizations Section ---
    st.header("📊 Model Performance Visualizations")

    st.subheader("Actual vs. Predicted Prices (on Test Data)")
    st.markdown("This chart shows how well the model's predictions align with the actual closing prices on data it has never seen before. The closer the points are to the gray dashed line, the more accurate the predictions.")

    # Create the scatter plot for actual vs. predicted
    fig = go.Figure()

    # Add actual vs. predicted scatter points
    fig.add_trace(go.Scatter(
        x=predictions_data['Actual'],
        y=predictions_data['Predicted'],
        mode='markers',
        name='Predictions',
        marker=dict(color='green', opacity=0.6)
    ))

    # Add a 45-degree line for reference (perfect prediction)
    perfect_line = [
        min(predictions_data['Actual'].min(), predictions_data['Predicted'].min()),
        max(predictions_data['Actual'].max(), predictions_data['Predicted'].max())
    ]
    fig.add_trace(go.Scatter(
        x=perfect_line,
        y=perfect_line,
        mode='lines',
        name='Perfect Prediction Line',
        line=dict(color='gray', width=2, dash='dot')
    ))

    fig.update_layout(
        xaxis_title="Actual Close Price (₹)",
        yaxis_title="Predicted Close Price (₹)",
        legend_title="Legend",
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

