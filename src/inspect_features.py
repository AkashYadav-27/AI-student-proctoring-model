
import pandas as pd

df = pd.read_csv("dataset/students_suspicious_behaviors.csv")

print("\nDATASET FEATURE STATISTICS:\n")

columns = [
    "face_x", "face_y", "face_w", "face_h",
    "left_eye_x", "left_eye_y",
    "right_eye_x", "right_eye_y",
    "left_hand_x", "left_hand_y",
    "right_hand_x", "right_hand_y",
    "head_pitch", "head_yaw", "head_roll",
    "phone_loc_x", "phone_loc_y", "phone_conf"
]

print(df[columns].describe().T.to_string())

print("\nCATEGORICAL FEATURE VALUES:\n")

for col in ["head_pose", "gaze_direction"]:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))
