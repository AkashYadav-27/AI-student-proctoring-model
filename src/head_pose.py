
import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0)

# Selected facial landmark indices
landmark_indices = [1, 152, 33, 263, 61, 291]

# Corresponding 3D face model points
face_3d = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -63.6, -12.5],
    [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0],
    [-28.9, -28.9, -24.1],
    [28.9, -28.9, -24.1]
], dtype=np.float64)

while True:
    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        face = results.multi_face_landmarks[0]

        face_2d = []

        for index in landmark_indices:
            landmark = face.landmark[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            face_2d.append([x, y])

        face_2d = np.array(face_2d, dtype=np.float64)

        focal_length = width
        center = (width / 2, height / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            face_3d,
            face_2d,
            camera_matrix,
            distortion
        )

        if success:
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

            pitch = angles[0]
            yaw = angles[1]
            roll = angles[2]

            if yaw < -15:
                direction = "Right"
            elif yaw > 15:
                direction = "Left"
            elif pitch < -15:
                direction = "Down"
            else:
                direction = "Forward"

            cv2.putText(
                frame,
                f"Direction: {direction}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Pitch: {pitch:.1f} Yaw: {yaw:.1f} Roll: {roll:.1f}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

    cv2.imshow("Head Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
face_mesh.close()
cv2.destroyAllWindows()
