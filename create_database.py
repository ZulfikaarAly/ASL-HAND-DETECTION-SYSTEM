import os
import pickle
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np


# Default to the provided ASL dataset location but allow overriding via env var.
DEFAULT_DATA_DIR = os.getenv(
    "ASL_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "asl_dataset", "asl_dataset"),
)


def _collect_landmarks_from_image(
    hands: mp.solutions.hands.Hands, img_path: str
) -> Tuple[bool, List[float]]:
    """Return (success, normalized_landmarks) for a single image path."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read image {img_path}")
        return False, []

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if not results.multi_hand_landmarks:
        return False, []

    hand_landmarks = results.multi_hand_landmarks[0]
    x_coords = [lm.x for lm in hand_landmarks.landmark]
    y_coords = [lm.y for lm in hand_landmarks.landmark]

    data_aux: List[float] = []
    for landmark in hand_landmarks.landmark:
        data_aux.append(landmark.x - min(x_coords))
        data_aux.append(landmark.y - min(y_coords))

    return True, data_aux


def main(data_dir: str = DEFAULT_DATA_DIR) -> None:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory '{data_dir}' does not exist. "
            "Set ASL_DATA_DIR if you want a different location."
        )

    class_dirs = sorted(
        d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
    )
    if not class_dirs:
        raise RuntimeError(f"No class folders found in '{data_dir}'.")

    data: List[List[float]] = []
    labels: List[str] = []
    total_images = 0
    processed_images = 0

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

    for class_name in class_dirs:
        class_path = os.path.join(data_dir, class_name)
        img_files = sorted(
            f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg"))
        )
        for img_name in img_files:
            img_path = os.path.join(class_path, img_name)
            total_images += 1

            success, landmark_vec = _collect_landmarks_from_image(hands, img_path)
            if not success:
                continue

            data.append(landmark_vec)
            labels.append(class_name)
            processed_images += 1

    if not data:
        raise RuntimeError("No landmarks were extracted from the dataset.")

    with open("data.pickle", "wb") as f:
        pickle.dump(
            {"data": np.asarray(data), "labels": np.asarray(labels), "classes": class_dirs},
            f,
        )

    print(
        f"Saved {processed_images}/{total_images} samples to 'data.pickle' "
        f"from {len(class_dirs)} classes located at '{data_dir}'."
    )


if __name__ == "__main__":
    main()


