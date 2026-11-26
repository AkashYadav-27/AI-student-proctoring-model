import time
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib

from ultralytics import YOLO


# ==========================================
# 1. LOAD MODELS
# ==========================================

print("Loading detection models...")

face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands_model = mp.solutions.hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

drawing = mp.solutions.drawing_utils

phone_model = YOLO("yolov8n.pt")

# Load trained ML model
proctoring_model = joblib.load("models/proctoring_model.pkl")

# Get expected feature order from training
expected_features = proctoring_model.feature_names_in_

print("All models loaded successfully!")


# ==========================================
# 2. HEAD POSE MODEL POINTS
# ==========================================

face_3d_indices = [1, 152, 33, 263, 61, 291]

face_3d_model = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -330.0, -65.0],
    [-225.0, 170.0, -135.0],
    [225.0, 170.0, -135.0],
    [-150.0, -150.0, -125.0],
    [150.0, -150.0, -125.0]
], dtype=np.float64)


def get_landmark_point(landmarks, index, width, height):

    point = landmarks[index]

    return (
        int(point.x * width),
        int(point.y * height)
    )


# ==========================================
# 3. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Webcam could not be opened.")

    face_mesh.close()
    hands_model.close()

    raise SystemExit


last_print = 0


# ==========================================
# 4. MAIN LOOP
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ==================================
        # FACE DETECTION
        # ==================================

        face_results = face_mesh.process(rgb_frame)

        face_present = 0
        no_of_face = 0

        head_pitch = np.nan
        head_yaw = np.nan
        head_roll = np.nan

        head_pose = None

        face_x = face_y = face_w = face_h = np.nan

        left_eye_x = left_eye_y = np.nan
        right_eye_x = right_eye_y = np.nan

        nose_tip_x = nose_tip_y = np.nan
        mouth_x = mouth_y = np.nan


        if face_results.multi_face_landmarks:

            no_of_face = len(
                face_results.multi_face_landmarks
            )

            face_present = 1

            # Use the first detected face for facial features
            face = face_results.multi_face_landmarks[0]

            landmarks = face.landmark


            # ------------------------------
            # HEAD POSE CALCULATION
            # ------------------------------

            face_2d = []

            for index in face_3d_indices:

                point = landmarks[index]

                face_2d.append([
                    point.x * width,
                    point.y * height
                ])

            face_2d = np.array(
                face_2d,
                dtype=np.float64
            )

            focal_length = width

            camera_matrix = np.array([
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1]
            ], dtype=np.float64)

            dist_coeffs = np.zeros((4, 1))

            pose_success, rotation_vector, translation_vector = cv2.solvePnP(
                face_3d_model,
                face_2d,
                camera_matrix,
                dist_coeffs
            )

            if pose_success:

                rotation_matrix, _ = cv2.Rodrigues(
                    rotation_vector
                )

                angles = cv2.RQDecomp3x3(
                    rotation_matrix
                )[0]

                head_pitch, head_yaw, head_roll = angles

                # Normalize pitch

                if head_pitch > 90:
                    head_pitch -= 180

                elif head_pitch < -90:
                    head_pitch += 180

                # Determine head direction

                if head_yaw < -15:
                    head_pose = "right"

                elif head_yaw > 15:
                    head_pose = "left"

                elif head_pitch > 15:
                    head_pose = "down"

                else:
                    head_pose = "forward"


            # ------------------------------
            # FACE BOUNDING BOX
            # ------------------------------

            x_values = [
                int(p.x * width)
                for p in landmarks
            ]

            y_values = [
                int(p.y * height)
                for p in landmarks
            ]

            x_min = max(0, min(x_values))
            y_min = max(0, min(y_values))

            x_max = min(width, max(x_values))
            y_max = min(height, max(y_values))

            face_x = x_min
            face_y = y_min

            face_w = x_max - x_min
            face_h = y_max - y_min


            # ------------------------------
            # FACIAL LANDMARKS
            # ------------------------------

            left_eye_x, left_eye_y = get_landmark_point(
                landmarks, 33, width, height
            )

            right_eye_x, right_eye_y = get_landmark_point(
                landmarks, 263, width, height
            )

            nose_tip_x, nose_tip_y = get_landmark_point(
                landmarks, 1, width, height
            )

            mouth_x, mouth_y = get_landmark_point(
                landmarks, 13, width, height
            )


            # Draw face landmarks

            drawing.draw_landmarks(
                frame,
                face,
                mp.solutions.face_mesh.FACEMESH_CONTOURS
            )

            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )


        # ==================================
        # HAND DETECTION
        # ==================================

        hand_results = hands_model.process(rgb_frame)

        hand_count = 0

        left_hand_x = left_hand_y = 0.0
        right_hand_x = right_hand_y = 0.0


        if hand_results.multi_hand_landmarks:

            hand_count = len(
                hand_results.multi_hand_landmarks
            )

            for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness
            ):

                label = handedness.classification[0].label

                hand_x = hand_landmarks.landmark[0].x
                hand_y = hand_landmarks.landmark[0].y

                if label == "Left":

                    left_hand_x = hand_x
                    left_hand_y = hand_y

                else:

                    right_hand_x = hand_x
                    right_hand_y = hand_y


                drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS
                )


        # ==================================
        # PHONE DETECTION
        # ==================================

        phone_present = 0

        phone_loc_x = 0
        phone_loc_y = 0

        phone_conf = 0.0


        phone_results = phone_model(
            frame,
            classes=[67],
            conf=0.4,
            verbose=False
        )

        for result in phone_results:

            for box in result.boxes:

                phone_present = 1

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                phone_loc_x = (x1 + x2) // 2
                phone_loc_y = (y1 + y2) // 2

                phone_conf = float(box.conf[0])


                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Phone: {phone_conf:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )


        # ==================================
        # CREATE FEATURE ROW
        # ==================================

        # Convert head angles from degrees to radians.
        # This conversion is provisional and must be
        # validated against the original training data.

        head_pitch_rad = np.radians(head_pitch)
        head_yaw_rad = np.radians(head_yaw)
        head_roll_rad = np.radians(head_roll)


        feature_row = {

            "face_present": face_present,
            "no_of_face": no_of_face,

            "face_x": face_x,
            "face_y": face_y,
            "face_w": face_w,
            "face_h": face_h,

            "left_eye_x": left_eye_x,
            "left_eye_y": left_eye_y,

            "right_eye_x": right_eye_x,
            "right_eye_y": right_eye_y,

            "nose_tip_x": nose_tip_x,
            "nose_tip_y": nose_tip_y,

            "mouth_x": mouth_x,
            "mouth_y": mouth_y,

            "face_conf": np.nan,

            "hand_count": hand_count,

            "left_hand_x": left_hand_x,
            "left_hand_y": left_hand_y,

            "right_hand_x": right_hand_x,
            "right_hand_y": right_hand_y,

            "hand_obj_interaction": np.nan,

            "head_pose": head_pose,

            "head_pitch": head_pitch_rad,
            "head_yaw": head_yaw_rad,
            "head_roll": head_roll_rad,

            "phone_present": phone_present,

            "phone_loc_x": phone_loc_x,
            "phone_loc_y": phone_loc_y,

            "phone_conf": phone_conf,

            "gaze_on_script": np.nan,
            "gaze_direction": np.nan,

            "gazePoint_x": np.nan,
            "gazePoint_y": np.nan,

            "pupil_left_x": np.nan,
            "pupil_left_y": np.nan,

            "pupil_right_x": np.nan,
            "pupil_right_y": np.nan
        }


        feature_df = pd.DataFrame([feature_row])


        # ==================================
        # ML MODEL PREDICTION
        # ==================================

        model_input = feature_df[expected_features]

        prediction = proctoring_model.predict(
            model_input
        )[0]

        probabilities = proctoring_model.predict_proba(
            model_input
        )[0]

        confidence = max(probabilities) * 100


        if prediction == 1:

            activity_status = "SUSPICIOUS ACTIVITY"
            status_color = (0, 0, 255)

        else:

            activity_status = "NORMAL ACTIVITY"
            status_color = (0, 255, 0)


        # ==================================
        # TERMINAL OUTPUT
        # ==================================

        if time.time() - last_print >= 1:

            print("\nLIVE FEATURE DATA:")

            print(
                feature_df.T.to_string(header=False)
            )

            print("\nMODEL PREDICTION:")

            print("Prediction:", activity_status)

            print(
                f"Model Confidence: {confidence:.2f}%"
            )

            last_print = time.time()


        # ==================================
        # DISPLAY INFORMATION
        # ==================================

        cv2.putText(
            frame,
            f"Face: {face_present} | Faces: {no_of_face}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Hands: {hand_count}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Phone: {phone_present}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Head: {head_pose}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        if not np.isnan(head_pitch):

            cv2.putText(
                frame,
                f"Pitch: {head_pitch:.1f} Yaw: {head_yaw:.1f}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )


        # Display ML prediction

        cv2.putText(
            frame,
            f"Status: {activity_status}",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.putText(
            frame,
            f"Model Confidence: {confidence:.1f}%",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        cv2.imshow(
            "AI Exam Proctoring",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


# ==========================================
# 5. RELEASE RESOURCES
# ==========================================

finally:

    cap.release()

    cv2.destroyAllWindows()

    face_mesh.close()
    hands_model.close()

    print("Feature extraction program stopped.")
