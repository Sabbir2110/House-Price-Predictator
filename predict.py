# ============================================================
# House Price Predictor
# Part 9: Prediction System
# ============================================================

import joblib
import pandas as pd

# ============================================================
# Load Model & Scaler
# ============================================================

print("=" * 60)
print("Loading Model...")
print("=" * 60)

model = joblib.load("models/random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

print("Model Loaded Successfully!")

# ============================================================
# User Input
# ============================================================

print("\nEnter House Information\n")

MedInc = float(input("Median Income: "))
HouseAge = float(input("House Age: "))
AveRooms = float(input("Average Rooms: "))
AveBedrms = float(input("Average Bedrooms: "))
Population = float(input("Population: "))
AveOccup = float(input("Average Occupancy: "))
Latitude = float(input("Latitude: "))
Longitude = float(input("Longitude: "))

# ============================================================
# Create DataFrame
# ============================================================

data = pd.DataFrame([[
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
]], columns=[
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
])

# ============================================================
# Scaling
# ============================================================

scaled_data = scaler.transform(data)

# ============================================================
# Prediction
# ============================================================

prediction = model.predict(scaled_data)

print("\n" + "=" * 60)
print(f"Predicted House Price : {prediction[0]:.4f}")
print("=" * 60)