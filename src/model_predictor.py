
import joblib

# Load trained model
model = joblib.load("models/proctoring_model.pkl")

# Get the exact feature order used during training
FEATURE_COLUMNS = list(model.feature_names_in__)


def predict_activity(feature_df):

    # Arrange features in the same order as training
    feature_df = feature_df[FEATURE_COLUMNS]

    # Predict class
    prediction = int(model.predict(feature_df)[0])

    # Get probability of suspicious class
    probability = model.predict_proba(feature_df)[0][1]

    return prediction, probability
