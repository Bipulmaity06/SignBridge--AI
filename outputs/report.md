# ASL Sign Language Recognition Evaluation Report

## 1. Summary
- **Selected Best Model**: Keras MLP
- **Test Accuracy**: **97.62%** (0.9762)
- **Macro F1**: 0.9710
- **Weighted F1**: 0.9761
- **Split Strategy**: per-class group-aware stratified split (sequence block size=50, min_groups_per_class=9)
- **Split Sizes**: Train raw=23093 (augmented=69279), Val=5819, Test=5726

## 2. Model Comparison
| Model | Val Accuracy | Test Accuracy | Test Macro-F1 | Train Time (s) |
|---|---:|---:|---:|---:|
| Keras MLP | 0.9734 | 0.9762 | 0.9710 | 80.56 |
| RandomForest | 0.9538 | 0.9546 | 0.9476 | 30.40 |
| SVM (RBF) | 0.9720 | 0.9714 | 0.9686 | 191.44 |

## 3. Visualizations
- Confusion Matrix: `outputs/confusion_matrix.png`
- Training Curves: `outputs/training_curves.png`

## 4. Top 10 Most Confused Pairs & Suggested Fixes
| Rank | Pair | Total Errors | Breakdown | Suggested Fix |
|---:|---|---:|---|---|
| 1 | R / U | 28 | R→U: 28, U→R: 0 | 'R' and 'U' differ by crossed vs parallel index/middle fingers; include x/z crossing offset features. |
| 2 | 6 / W | 17 | 6→W: 17, W→6: 0 | Digit '6' and letter 'W' both extend index, middle, and ring fingers; separate using thumb-to-pinky contact (present in '6', absent in 'W'). |
| 3 | 1 / X | 7 | 1→X: 7, X→1: 0 | Collect more varied webcam samples for '1' and 'X' (via src/collect.py) and consider adding explicit pairwise fingertip-to-thumb distance/angle features. |
| 4 | 1 / Z | 7 | 1→Z: 7, Z→1: 0 | Collect more varied webcam samples for '1' and 'Z' (via src/collect.py) and consider adding explicit pairwise fingertip-to-thumb distance/angle features. |
| 5 | M / N | 7 | M→N: 1, N→M: 6 | Letters 'M' and 'N' differ mainly in whether 3 vs 2 fingers drape over the thumb; ensure good z-depth/front-view lighting or add explicit knuckle-over-thumb pairwise distances. |
| 6 | 0 / O | 5 | 0→O: 2, O→0: 3 | Digits '0' and letter 'O' share the same closed-circle fingerspelling posture; include thumb-to-index contact angle/distance features or context-aware letter/digit decoding. |
| 7 | 2 / V | 4 | 2→V: 4, V→2: 0 | Digit '2' and letter 'V' both extend index + middle fingers in a V-shape; distinguish via finger spread angle, palm orientation, or domain context. |
| 8 | A / T | 3 | A→T: 0, T→A: 3 | Collect more varied webcam samples for 'A' and 'T' (via src/collect.py) and consider adding explicit pairwise fingertip-to-thumb distance/angle features. |
| 9 | E / M | 3 | E→M: 3, M→E: 0 | Collect more varied webcam samples for 'E' and 'M' (via src/collect.py) and consider adding explicit pairwise fingertip-to-thumb distance/angle features. |
| 10 | J / Z | 3 | J→Z: 3, Z→J: 0 | Collect more varied webcam samples for 'J' and 'Z' (via src/collect.py) and consider adding explicit pairwise fingertip-to-thumb distance/angle features. |

## 5. Per-Class Precision, Recall, and F1
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0.8571 | 0.8000 | 0.8276 | 30 |
| 1 | 1.0000 | 0.8353 | 0.9103 | 85 |
| 2 | 1.0000 | 0.9570 | 0.9780 | 93 |
| 3 | 0.9900 | 1.0000 | 0.9950 | 99 |
| 4 | 1.0000 | 0.9899 | 0.9949 | 99 |
| 5 | 0.9804 | 1.0000 | 0.9901 | 100 |
| 6 | 0.9878 | 0.8265 | 0.9000 | 98 |
| 7 | 0.9894 | 1.0000 | 0.9947 | 93 |
| 8 | 1.0000 | 0.9684 | 0.9840 | 95 |
| 9 | 0.9900 | 1.0000 | 0.9950 | 99 |
| A | 0.9667 | 1.0000 | 0.9831 | 174 |
| B | 0.9941 | 0.9941 | 0.9941 | 169 |
| C | 0.9765 | 0.9881 | 0.9822 | 168 |
| D | 0.9947 | 0.9947 | 0.9947 | 188 |
| E | 0.9897 | 0.9797 | 0.9847 | 197 |
| F | 1.0000 | 0.9954 | 0.9977 | 217 |
| G | 1.0000 | 0.9902 | 0.9951 | 204 |
| H | 0.9900 | 0.9950 | 0.9925 | 200 |
| I | 0.9626 | 0.9890 | 0.9756 | 182 |
| J | 1.0000 | 0.9746 | 0.9871 | 197 |
| K | 1.0000 | 1.0000 | 1.0000 | 216 |
| L | 1.0000 | 1.0000 | 1.0000 | 211 |
| M | 0.9098 | 0.9680 | 0.9380 | 125 |
| N | 0.9691 | 0.9126 | 0.9400 | 103 |
| O | 0.9842 | 0.9639 | 0.9740 | 194 |
| P | 0.9938 | 0.9938 | 0.9938 | 162 |
| Q | 0.9825 | 0.9825 | 0.9825 | 171 |
| R | 0.9769 | 0.8535 | 0.9111 | 198 |
| S | 0.9813 | 0.9906 | 0.9859 | 212 |
| T | 0.9945 | 0.9837 | 0.9891 | 184 |
| U | 0.8704 | 0.9641 | 0.9148 | 195 |
| V | 0.9795 | 0.9948 | 0.9871 | 192 |
| W | 0.9179 | 0.9896 | 0.9524 | 192 |
| X | 0.9487 | 1.0000 | 0.9737 | 185 |
| Y | 1.0000 | 0.9856 | 0.9928 | 209 |
| Z | 0.9356 | 0.9947 | 0.9643 | 190 |

## 6. Dataset Notes & Residual Risks
- **Class Imbalance**: The ASL Digits dataset contains 500 raw images per digit (`0`-`9`), whereas the ASL Alphabet dataset contains 3,000 raw images per letter (`A`-`Z`, capped at 1500). Balanced class weights and landmark augmentation mitigate this.
- **Near-Duplicate / Sequential Frames**: Both datasets come from burst/video captures with high frame-to-frame similarity (and exact duplicate files in Digits). Grouping by sequence blocks (size=50) and file MD5 hash prevents adjacent-frame leakage across splits, though samples recorded in the same studio session/background still share lighting and signer identity.
- **Static vs Dynamic Signs**: ASL letters `J` and `Z` are motion signs in real ASL; static-frame classifiers recognize their end/hold pose only.
