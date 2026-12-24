import pandas as pd
import numpy as np
import joblib # For loading the pre-trained scaler
import os
import json
from sklearn.model_selection import train_test_split # Added back for potential future use or if needed for analysis
from sklearn.preprocessing import MinMaxScaler
# Added imports for plotting
import matplotlib.pyplot as plt
import seaborn as sns

import time
from datetime import timedelta

from typing import List, Dict, Tuple, Union, Optional
import re
import time # Ensure time is imported for sleep

# For loading Keras model
import tensorflow as tf # Import tensorflow

# Deterministic recommender: a (method, property, direction) lookup table. This script
# used to send both the suitability judgement and the optimization advice to a hosted
# language model; both are now fixed computations with no external call of any kind.
import recommender


# Configuration
# NOTE: Update this path to your actual file location
DATA_FILE_PATH = "./aunp_synthesis_cancer_treatment_v3_transformed.csv"
MODEL_DIR = "saved_models"
RANDOM_STATE = 42
TEST_SIZE = 0.2 # Used for splitting data if needed for evaluation

# --- Model and Scaler File Prefixes/Extensions ---
# We will find the latest files based on these prefixes and extensions
MODEL_PREFIX = "best_dl_model"
MODEL_EXTENSION = ".keras"
SCALER_X_PREFIX = "scaler_X"
SCALER_Y_PREFIX = "scaler_y"
SCALER_EXTENSION = ".joblib"
EXPLANATION_PREFIX = "aunp_synthesis_explanation"
EXPLANATION_EXTENSION = ".md"
INSIGHTS_PREFIX = "feature_insights"
INSIGHTS_EXTENSION = ".json"
CORRELATION_PLOT_PREFIX = "correlation_matrix"
CORRELATION_PLOT_EXTENSION = ".png"


# Target columns (the outputs your ML model predicts)
TARGET_COLS = ['Particle_Size_nm', 'Zeta_Potential_mV', 'Drug_Loading_Efficiency_%',
               'Targeting_Efficiency_%', 'Cytotoxicity_%']

# Create output directory if it doesn't exist
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    print(f"Created directory: {MODEL_DIR}")

# Generate a timestamp for saving files
timestamp = time.strftime("%Y%m%d_%H%M%S")

# --- Helper function to find the latest file with a given prefix and extension ---
def find_latest_file(directory, prefix, extension):
    latest_file = None
    latest_time_struct = None # Initialize with None for comparison
    try:
        for f_name in os.listdir(directory):
            if f_name.startswith(prefix) and f_name.endswith(extension):
                # Extract timestamp (assumingYYYYMMDD_HHMMSS format after prefix)
                # Adjusted slicing to handle prefix length and extension length
                # Find the part of the string between the prefix and the extension
                start_index = len(prefix)
                end_index = f_name.rfind(extension) # Use rfind to handle cases where prefix/extension might appear in timestamp
                if end_index == -1: continue # Skip if extension not found

                timestamp_str_candidate = f_name[start_index:end_index]

                # Check if the part between prefix and extension looks like a timestamp
                # It should start with '_' and then the timestamp format
                if timestamp_str_candidate.startswith('_') and len(timestamp_str_candidate) == len("_YYYYMMDD_HHMMSS"):
                    timestamp_str = timestamp_str_candidate[1:] # Remove the leading underscore
                    try:
                        # Parse the timestamp string into a time.struct_time object
                        file_time_struct = time.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        # Compare time.struct_time objects directly
                        if latest_time_struct is None or file_time_struct > latest_time_struct:
                            latest_time_struct = file_time_struct
                            latest_file = f_name
                    except ValueError:
                        continue # Skip files with incorrect timestamp format
    except FileNotFoundError:
        print(f"Warning: Directory '{directory}' not found.")
        return None
    except Exception as e:
        print(f"Error finding latest file in '{directory}': {e}")
        return None # Return None on error
    return latest_file


# --- Load Data ---
# Load the full dataset for analysis and potential future use (like evaluation)
df = pd.DataFrame() # Initialize df before loading
print(f"Loading data from: {DATA_FILE_PATH}")
try:
    df = pd.read_csv(DATA_FILE_PATH)
    print("Data loaded successfully.")
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: Data file not found at {DATA_FILE_PATH}")
    print("Proceeding with empty DataFrame. Some features may not work.")
except Exception as e:
    print(f"Error loading data from {DATA_FILE_PATH}: {e}")
    print("Proceeding with empty DataFrame. Some features may not work.")


# --- Load Explanation and Criteria ---
# The script needs the explanation text and suitability criteria to build prompts.
# It should load these from the files saved by a previous run.

latest_explanation_file = find_latest_file(MODEL_DIR, EXPLANATION_PREFIX, EXPLANATION_EXTENSION)
latest_insights_file = find_latest_file(MODEL_DIR, INSIGHTS_PREFIX, INSIGHTS_EXTENSION)

explanation_text = "Explanation text not loaded. Please run the script once with data loading enabled to generate this file."
feature_insights = {} # Needed for optimization prompt generation
suitability_criteria = { # Default criteria if insights not loaded
    'Particle_Size_nm': {'ideal_range': (40, 100), 'description': "Optimal particle size range..."},
    'Zeta_Potential_mV': {'ideal_range': (-30, -5), 'description': "Zeta potential indicates..."},
    'Drug_Loading_Efficiency_%': {'ideal_range': (70, 100), 'description': "Indicates how efficiently..."},
    'Targeting_Efficiency_%': {'ideal_range': (75, 100), 'description': "Measures how well..."},
    'Cytotoxicity_%': {'ideal_range': (70, 90), 'description': "Indicates toxicity to..."}
}


if latest_explanation_file:
    explanation_path = os.path.join(MODEL_DIR, latest_explanation_file)
    try:
        with open(explanation_path, 'r') as f:
            explanation_text = f.read()
        print(f"Loaded explanation text from {explanation_path}")
    except FileNotFoundError:
        print(f"Error: Explanation text file not found at {explanation_path}")
    except Exception as e:
        print(f"Error loading explanation text: {e}")


if latest_insights_file:
    insights_path = os.path.join(MODEL_DIR, latest_insights_file)
    try:
        with open(insights_path, 'r') as f:
            feature_insights = json.load(f)
            # Update suitability criteria from insights if available and structured correctly
            # Assuming criteria might be stored in insights or you have a separate config
            # For robustness, explicitly define criteria here or load from a known config file.
            # Using the hardcoded criteria from the original script for consistency.
            suitability_criteria = {
                'Particle_Size_nm': {'ideal_range': (40, 100), 'description': "Optimal particle size range for gold nanoparticles in cancer treatment. Particles should be large enough to carry drug payload but small enough to penetrate tumor tissue via the EPR effect."},
                'Zeta_Potential_mV': {'ideal_range': (-30, -5), 'description': "Zeta potential indicates surface charge and stability. Slightly negative values promote stability while facilitating cellular uptake."},
                'Drug_Loading_Efficiency_%': {'ideal_range': (70, 100), 'description': "Indicates how efficiently the drug is loaded onto nanoparticles. Higher values mean more effective drug delivery."},
                'Targeting_Efficiency_%': {'ideal_range': (75, 100), 'description': "Measures how well nanoparticles target cancer cells. Higher values indicate better specificity for cancer cells."},
                'Cytotoxicity_%': {'ideal_range': (70, 90), 'description': "Indicates toxicity to cancer cells. Should be high enough to effectively kill cancer cells but not excessively toxic."}
            }
            print(f"Loaded feature insights from {insights_path}")
            print("Using hardcoded suitability criteria (consider loading from config).")
    except FileNotFoundError:
        print(f"Error: Feature insights file not found at {insights_path}")
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {insights_path}")
    except Exception as e:
        print(f"Error loading feature insights: {e}")


# --- Load the pre-trained ML Model and Scalers ---
ml_model = None
scaler_X = None # Scaler for input features
scaler_y = None # Scaler for output targets

# Find the latest model and scaler files
latest_model_file = find_latest_file(MODEL_DIR, MODEL_PREFIX, MODEL_EXTENSION)
latest_scaler_X_file = find_latest_file(MODEL_DIR, SCALER_X_PREFIX, SCALER_EXTENSION)
latest_scaler_Y_file = find_latest_file(MODEL_DIR, SCALER_Y_PREFIX, SCALER_EXTENSION)


if latest_model_file:
    model_path = os.path.join(MODEL_DIR, latest_model_file)
    try:
        ml_model = tf.keras.models.load_model(model_path)
        print(f"ML model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading ML model from {model_path}: {e}")
else:
    print(f"Error: No latest model file found with prefix '{MODEL_PREFIX}' in {MODEL_DIR}. Cannot make predictions.")


if latest_scaler_X_file:
    scaler_x_path = os.path.join(MODEL_DIR, latest_scaler_X_file)
    try:
        scaler_X = joblib.load(scaler_x_path)
        print(f"Scaler X loaded successfully from {scaler_x_path}")
    except Exception as e:
        print(f"Error loading Scaler X from {scaler_x_path}: {e}")
else:
    print(f"Error: No latest Scaler X file found with prefix '{SCALER_X_PREFIX}' in {MODEL_DIR}. Cannot preprocess input.")


if latest_scaler_Y_file:
    scaler_y_path = os.path.join(MODEL_DIR, latest_scaler_Y_file)
    try:
        scaler_y = joblib.load(scaler_y_path)
        print(f"Scaler y loaded successfully from {scaler_y_path}")
    except Exception as e:
        print(f"Error loading Scaler y from {scaler_y_path}: {e}")
else:
     print(f"Error: No latest Scaler y file found with prefix '{SCALER_Y_PREFIX}' in {MODEL_DIR}. Cannot inverse transform output.")


# --- Determine Input Features (excluding targets and suitability) ---
# This requires loading the data schema or inferring from loaded data/insights.
# Since we load the data initially to generate insights, we can use its columns.
input_features = []
# Use the loaded df to identify input features if available
if not df.empty:
    input_features = [col for col in df.columns if col not in TARGET_COLS and col != 'Suitable_for_Cancer_Treatment']
    print(f"Identified input features from loaded data: {input_features}")
else:
    print("Warning: Data not loaded, cannot identify input features dynamically.")


# --- Function to plot Correlation Matrix ---
def plot_correlation_matrix(df, save_path):
    """
    Calculates and plots the correlation matrix for the DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame containing the data.
        save_path (str): The path to save the correlation matrix plot.
    """
    if df.empty:
        print("Cannot plot correlation matrix: DataFrame is empty.")
        return

    print("\nGenerating correlation matrix plot...")
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.empty:
        print("Cannot plot correlation matrix: No numeric columns found in DataFrame.")
        return

    correlation_matrix = numeric_df.corr()

    plt.figure(figsize=(12, 10)) # Adjust figure size as needed
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Matrix of AuNP Synthesis Data')
    plt.tight_layout()

    try:
        plt.savefig(save_path)
        print(f"Correlation matrix plot saved to: {save_path}")
    except Exception as e:
        print(f"Error saving correlation matrix plot to {save_path}: {e}")

    # plt.show() # Uncomment to display the plot immediately


# --- Generate and save Correlation Matrix Plot ---
if not df.empty:
    correlation_plot_path = os.path.join(MODEL_DIR, f"{CORRELATION_PLOT_PREFIX}_{timestamp}{CORRELATION_PLOT_EXTENSION}")
    plot_correlation_matrix(df, correlation_plot_path)
else:
    print("Skipping correlation matrix plot generation due to empty DataFrame.")


# --- Function to get user input for a single sample ---
def get_user_input(input_features):
    """Prompts the user to enter values for each input feature."""
    print("\nPlease enter the synthesis parameters for a single sample:")
    sample_data = {}
    for feature in input_features:
        while True:
            try:
                value = float(input(f"Enter value for '{feature}': "))
                sample_data[feature] = value
                break
            except ValueError:
                print("Invalid input. Please enter a numerical value.")
    return pd.Series(sample_data) # Return as a pandas Series


# --- Main execution flow ---
if __name__ == '__main__':
    # Check if model and scalers are loaded and input features are identified
    if ml_model is None or scaler_X is None or scaler_y is None:
        print("\nCannot proceed with prediction or analysis without loaded ML model and scalers.")
    elif not input_features:
         print("\nCannot proceed with prediction or analysis without identified input features.")
    else:
        # Get user input for a single sample
        user_sample_input = get_user_input(input_features)

        # Preprocess the input (scale X)
        # The scaler expects a 2D array (number of samples, number of features)
        user_sample_scaled = scaler_X.transform(user_sample_input.values.reshape(1, -1))

        # Make prediction using the ML model
        try:
            # Keras model predict returns a numpy array
            predicted_outputs_scaled = ml_model.predict(user_sample_scaled)

            # Inverse transform the predicted outputs using scaler_y
            predicted_outputs_unscaled = scaler_y.inverse_transform(predicted_outputs_scaled)

            # Extract the first (and only) sample's predictions
            predicted_output_values = predicted_outputs_unscaled[0]

            # Create a Series for the predicted outputs
            predicted_output_series = pd.Series(predicted_output_values, index=TARGET_COLS)

            print("\n--- Predicted AuNP Properties ---")
            for prop, value in predicted_output_series.items():
                print(f"{prop}: {value:.4f}")
            print("-" * 30)

            # Combine the input parameters and the predicted outputs into one sample
            combined_sample = pd.concat([user_sample_input, predicted_output_series])

            # --- Suitability check (deterministic) ---
            # Every predicted property is tested against its window. This used to be a
            # call to a hosted language model, which could judge the same sample
            # differently on two runs; the window test cannot.
            print("\n--- Suitability Check (range-based) ---")
            out_of_range = [
                (prop, combined_sample[prop], crit['ideal_range'])
                for prop, crit in suitability_criteria.items()
                if prop in combined_sample.index
                and not (crit['ideal_range'][0] <= combined_sample[prop] <= crit['ideal_range'][1])
            ]
            predicted_suitability_label = 0 if out_of_range else 1
            print(f"Predicted Suitable: {'Yes' if predicted_suitability_label == 1 else 'No'}")
            for prop, value, (low, high) in out_of_range:
                print(f"  {prop}: {value:.4f} outside ({low}, {high})")
            print("-" * 30)

            # --- Deterministic Optimization Recommendations ---
            # Every recommendation is a fixed (synthesis method, property,
            # direction-of-deviation) lookup with a one-line mechanistic justification.
            # No external call, no latency, no hallucination risk.
            print("\n--- Generating Optimization Recommendations (rule-based) ---")
            sample_dict = combined_sample.to_dict()
            success_pred = None if predicted_suitability_label is None else bool(predicted_suitability_label)
            report = recommender.build_recommendation_report(
                user_input=sample_dict,        # used to infer the synthesis method
                predictions=sample_dict,        # property values (criteria keys are read from here)
                criteria=suitability_criteria,
                use_case="cancer treatment",
                max_items=3,
                success_prediction=success_pred,  # reconcile with the suitability verdict
            )
            optimization_suggestion = report["markdown"]

            print("\n--- Optimization Recommendation (based on rule table) ---")
            print(optimization_suggestion)
            print("-" * 30)


        except Exception as e:
            print(f"\nAn error occurred during prediction or analysis: {e}")
            # Provide more specific error messages if possible
            if "shape" in str(e) and ("scaler" in str(e) or "model" in str(e)):
                 print("Hint: Check if the input features provided match the number of features the scalers/model were fitted/trained on.")
                 print("Also ensure the scaler_X and scaler_y files match the model they are used with.")
            else:
                 print("Please check your model file, scaler files, and input data format.")


else:
    print("Skipping prediction and analysis because input features could not be identified or data loading failed.")