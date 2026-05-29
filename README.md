Real-Time Sign Language Detection System
=======================================

This project captures hand-sign images, builds a landmark dataset with MediaPipe, trains a Random Forest classifier, and performs real-time inference from a webcam feed.

## Project layout
- `collect_imgs.py` — capture dataset images class-by-class from a webcam.
- `create_database.py` — extract MediaPipe hand-landmark features and store them in `data.pickle`.
- `train_classifier.py` — train a Random Forest model on `data.pickle` and save `model.p`.
- `inference_classifier.py` — run the trained model on a live webcam stream and overlay the predicted sign.
- `requirements.txt` — Python dependencies.

## Quick start
1. Install dependencies (Python 3.9+ recommended):
   ```
   python -m pip install -r requirements.txt
   ```
2. Collect images for each class:
   ```
   python collect_imgs.py
   ```
   - For each class, press `q` to start capturing 100 images. Press `t` anytime to stop/exit.
3. Build the landmark database:
   ```
   python create_database.py
   ```
4. Train the classifier:
   ```
   python train_classifier.py
   ```
5. Run real-time inference (ensure `model.p` exists):
   ```
   python inference_classifier.py
   ```

## Demo

![ASL Detection Demo](demo.jpg)

The system detects 21 hand landmarks via MediaPipe and predicts the sign in real time. Trained on 36 classes (A–Z, 0–9).

## Notes
- The provided dataset lives at `./asl_dataset/asl_dataset` (digits 0–9 and letters A–Z). Override with `ASL_DATA_DIR=/path/to/data` if needed.
- `create_database.py` extracts MediaPipe landmarks into `data.pickle`; `train_classifier.py` trains the Random Forest and writes `model.p`.
- Adjust camera index ranges and capture sizes in the scripts as needed.


