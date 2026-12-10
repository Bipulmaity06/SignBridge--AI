# ASL Sign Language Recognition (A–Z & 0–9)

End-to-end American Sign Language (ASL) fingerspelling and digits recognition system built with **MediaPipe Hands**, **TensorFlow/Keras**, **scikit-learn**, **OpenCV**, and **Streamlit**.

## Project Structure

```text
├── American Sign Language Digits Dataset/   # Digits 0-9 (uses Input Images - Sign <d>)
├── asl_alphabet_train/                      # Letters A-Z (ignores del, nothing, space)
├── data/
│   ├── landmarks.csv                        # Extracted normalized 126-D landmarks + metadata
│   └── extraction_report.txt                # Per-class MediaPipe detection rates
├── models/
│   ├── best_model.keras                     # Selected best classifier (Keras MLP)
│   ├── mlp_model.keras                      # Model A: Keras MLP
│   ├── rf_model.joblib                      # Model B1: RandomForest baseline
│   ├── svm_model.joblib                     # Model B2: SVM (RBF) baseline
│   ├── scaler.joblib                        # StandardScaler fitted on augmented train split
│   ├── labels.json                          # Canonical 36 class labels ("0".."9", "A".."Z")
│   ├── model_meta.json                      # Model comparison & metadata
│   └── training_history.json                # Keras training/validation curves
├── outputs/
│   ├── dataset_inspection.txt               # Step 0 class/count/size inspection table
│   ├── confusion_matrix.png                 # 36x36 test confusion matrix
│   ├── training_curves.png                  # MLP loss & accuracy curves
│   ├── evaluation_metrics.json              # Precision, recall, F1 & top confused pairs
│   └── report.md                            # Full evaluation report
├── src/
│   ├── config.py                            # Paths, class lists, and hyperparameters
│   ├── utils.py                             # Shared normalize(), dataset discovery, model loading
│   ├── extract.py                           # Step 0 & Step 2: inspect & extract landmarks
│   ├── train.py                             # Step 3 & Step 4: augment & train models
│   ├── evaluate.py                          # Step 5: metrics, plots, confused pairs, report.md
│   ├── live.py                              # Step 6: OpenCV webcam app + word builder + TTS
│   └── collect.py                           # Step 8: collect custom webcam samples + --retrain
├── tests/
│   └── test_utils.py                        # Unit tests for shared normalize()
├── app.py                                   # Step 7: Streamlit app (webrtc + image upload)
├── requirements.txt                         # Pinned Python 3.9-3.11 dependencies
└── README.md
```

## Setup

Python **3.9–3.11** is recommended (`mediapipe==0.10.21` + `tensorflow==2.15.1`).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Order

1. **Inspect datasets & extract landmarks** (up to 1,500 images per class, skips images with no hand detected):
   ```powershell
   python src/extract.py
   ```
   *(Optional inspection only: `python src/extract.py --inspect-only`)*

2. **Train models** (group-aware 70/15/15 split, train-only landmark augmentation, Keras MLP + RandomForest + SVM):
   ```powershell
   python src/train.py
   ```

3. **Evaluate & generate report**:
   ```powershell
   python src/evaluate.py
   ```

4. **Run real-time OpenCV webcam app**:
   ```powershell
   python src/live.py
   ```
   - Holds the same smoothed sign for `1.5s` to append to the built sentence.
   - Keys: `SPACE` = add space, `BACKSPACE` = delete character, `C` = clear, `S` = speak via `pyttsx3`, `Q` = quit.

5. **Run Streamlit web app** (live webcam via `streamlit-webrtc` + image upload tab):
   ```powershell
   streamlit run app.py
   ```

6. **Collect custom webcam samples & retrain**:
   ```powershell
   python src/collect.py --label A --samples 100 --retrain
   ```

7. **Run unit tests**:
   ```powershell
   pytest tests -v
   ```

## Results Summary

- **Dataset Extraction**: 34,638 detected hand samples out of 44,000 sampled images (78.72% overall detection rate across 36 classes).
- **Split Strategy**: Per-class group-aware stratified 70/15/15 split (grouping consecutive 50-frame sequence blocks and identical image MD5 hashes) -> `train_raw=23,093` (`augmented=69,279`), `val=5,819`, `test=5,726`.
- **Model Comparison**:

| Model | Val Accuracy | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| **Keras MLP (Selected)** | **0.9734** | **0.9762** | **0.9710** |
| SVM (RBF) | 0.9720 | 0.9714 | 0.9686 |
| RandomForest | 0.9538 | 0.9546 | 0.9476 |

- **Top Confused Pairs (Test Set)**: `R/U` (28), `6/W` (17), `1/X` (7), `1/Z` (7), `M/N` (7), `0/O` (5), `2/V` (4), `A/T` (3), `E/M` (3), `J/Z` (3). See `outputs/report.md` for targeted feature/data fixes.

## Limitations

- **Near-Duplicate & Studio Bias**: Even with sequence-block and MD5-hash group splitting, samples from the same recording session share signer hand geometry, camera distance, and lighting. Generalization to new users benefits from collecting personal webcam samples with `src/collect.py`.
- **Class Imbalance & Detection Yield**: Digits have 500 raw images/class (vs. 3,000 raw for letters, capped at 1,500), and Digit `0` achieved a 29.40% MediaPipe detection rate (147 samples) because cropped black-background side-view `0` hands often touch the image edge.
- **Dynamic Signs (`J`, `Z`)**: Real ASL `J` and `Z` involve motion; a single-frame landmark classifier recognizes static hold poses only.
- **Ambiguous Static Shapes**: Pairs like `0`/`O`, `2`/`V`, `6`/`W`, and `R`/`U` have nearly identical static silhouettes from a single 2D/pseudo-3D camera view.
