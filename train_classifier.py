import pickle
from typing import Any, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def main() -> None:
    try:
        with open("data.pickle", "rb") as f:
            dataset: Dict[str, Any] = pickle.load(f)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "data.pickle not found. Run create_database.py first to "
            "extract landmarks from the dataset."
        ) from exc

    data = np.asarray(dataset["data"])
    labels = np.asarray(dataset["labels"])
    if data.size == 0 or labels.size == 0:
        raise RuntimeError("Loaded empty dataset from data.pickle.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    x_train, x_test, y_train, y_test = train_test_split(
        data, y, test_size=0.2, shuffle=True, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    y_predict = model.predict(x_test)
    score = accuracy_score(y_predict, y_test)
    print(f"{score * 100:.2f}% of samples were classified correctly!")
    print("Per-class report:")
    print(
        classification_report(
            y_test, y_predict, target_names=label_encoder.inverse_transform(sorted(set(y)))
        )
    )

    with open("model.p", "wb") as f:
        pickle.dump(
            {
                "model": model,
                "label_encoder_classes": label_encoder.classes_.tolist(),
            },
            f,
        )

    print("Model training completed successfully and saved as 'model.p'!")


if __name__ == "__main__":
    main()


