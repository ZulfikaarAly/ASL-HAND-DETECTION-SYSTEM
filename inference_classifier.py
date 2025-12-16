import pickle
import time
from typing import List

import cv2
import mediapipe as mp
import numpy as np
from sklearn.preprocessing import LabelEncoder


def _load_model():
    with open("./model.p", "rb") as f:
        model_dict = pickle.load(f)

    model = model_dict["model"]
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(model_dict["label_encoder_classes"])
    return model, label_encoder


def main() -> None:
    try:
        model, label_encoder = _load_model()
        print("Model and label encoder loaded successfully!")
    except Exception as exc:  # pragma: no cover - runtime only
        print(f"Error loading model: {exc}")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(
        static_image_mode=False, min_detection_confidence=0.3, max_num_hands=1
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    time.sleep(2)  # Allow camera to warm up
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame. Exiting.")
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            data_aux: List[float] = []
            x_coords = []
            y_coords = []

            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                for landmark in hand_landmarks.landmark:
                    x_coords.append(landmark.x)
                    y_coords.append(landmark.y)

                for landmark in hand_landmarks.landmark:
                    data_aux.append(landmark.x - min(x_coords))
                    data_aux.append(landmark.y - min(y_coords))

            try:
                prediction = model.predict([np.asarray(data_aux)])
                predicted_label = label_encoder.inverse_transform(
                    [int(prediction[0])]
                )[0]

                x1 = int(min(x_coords) * width) - 10
                y1 = int(min(y_coords) * height) - 10
                x2 = int(max(x_coords) * width) - 10
                y2 = int(max(y_coords) * height) - 10

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(
                    frame,
                    predicted_label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
            except Exception as exc:
                print(f"Error during prediction: {exc}")

        cv2.imshow("Sign Language Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


