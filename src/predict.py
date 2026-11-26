
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/proctoring_model.pkl")

print("Model loaded successfully!")

# Display expected feature columns
print("\nModel expected features:")

if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)
else:
    print("Feature names are not directly available.")

