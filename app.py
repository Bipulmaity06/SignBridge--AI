"""STEP 7: Streamlit Web Application for ASL Recognition (Live Webcam + Image Upload).

Run:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.utils import (
    landmarks_from_mediapipe_results,
    load_model_bundle,
    predict_proba_single,
)

st.set_page_config(page_title="ASL Sign Language Recognition", page_icon="🤟", layout="wide")


@st.cache_resource
def get_cached_model_bundle():
    """Load and cache trained model, scaler, labels, and metadata."""
    return load_model_bundle()


def speak_text(text: str) -> Optional[str]:
    """Speak text using pyttsx3 in a background thread; returns an error message on failure."""
    cleaned = text.strip()
    if not cleaned:
        return "Sentence is empty."
    try:
        import pyttsx3

        def _speak() -> None:
            engine = pyttsx3.init()
            engine.say(cleaned)
            engine.runAndWait()

        threading.Thread(target=_speak, daemon=True).start()
        return None
    except Exception as exc:
        return f"TTS unavailable: {exc}"


class ASLVideoProcessor(VideoProcessorBase):
    """WebRTC frame processor for real-time MediaPipe landmark extraction and prediction."""

    def __init__(self, model, scaler, labels, model_type: str) -> None:
        self.model = model
        self.scaler = scaler
        self.labels = labels
        self.model_type = model_type
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        self.hold_duration = config.HOLD_DURATION_SEC

        self.lock = threading.Lock()
        self.history: Deque[Optional[Tuple[str, float]]] = deque(
            maxlen=config.SMOOTHING_WINDOW
        )
        self.current_label: Optional[str] = None
        self.current_conf: float = 0.0
        self.built_text: str = ""
        self._candidate_label: Optional[str] = None
        self._candidate_start: float = time.time()

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MP_MAX_NUM_HANDS,
            min_detection_confidence=config.MP_LIVE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_LIVE_MIN_TRACKING_CONFIDENCE,
        )

    def _smooth(self) -> Tuple[Optional[str], float]:
        valid = [item for item in self.history if item is not None]
        if len(valid) < 3:
            return None, 0.0
        counts = Counter(lbl for lbl, _ in valid)
        top_label, top_count = counts.most_common(1)[0]
        if top_count < 3:
            return None, 0.0
        confs = [conf for lbl, conf in valid if lbl == top_label]
        return top_label, float(np.mean(confs))

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(img, hand_lms, self.mp_hands.HAND_CONNECTIONS)
            features = landmarks_from_mediapipe_results(results)
            probs = predict_proba_single(features, self.model, self.scaler, self.model_type)
            top_idx = int(np.argmax(probs))
            top_conf = float(probs[top_idx])
            if top_conf >= self.confidence_threshold:
                self.history.append((self.labels[top_idx], top_conf))
            else:
                self.history.append(None)
        else:
            self.history.append(None)

        pred_lbl, pred_conf = self._smooth()
        now = time.time()

        with self.lock:
            self.current_label = pred_lbl
            self.current_conf = pred_conf
            if pred_lbl is not None:
                if pred_lbl == self._candidate_label:
                    if now - self._candidate_start >= self.hold_duration:
                        self.built_text += pred_lbl
                        self._candidate_start = now
                else:
                    self._candidate_label = pred_lbl
                    self._candidate_start = now
            else:
                self._candidate_label = None
                self._candidate_start = now

            text_preview = self.built_text[-36:]

        badge = (
            f"{pred_lbl} ({pred_conf * 100:.1f}%)"
            if pred_lbl is not None
            else "No confident sign"
        )
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (20, 24, 30), -1)
        cv2.putText(img, f"Sign: {badge}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 230, 120), 2)
        cv2.putText(img, f"Word: {text_preview}", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def main() -> None:
    st.title("ASL Sign Language Recognition (A-Z & 0-9)")
    st.caption("MediaPipe 2-hand normalized landmarks (126 features) + trained classifier")

    try:
        model, scaler, labels, meta = get_cached_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python src/extract.py` and `python src/train.py` before launching the app.")
        st.stop()

    model_type = meta.get("best_model_type", "keras")

    with st.sidebar:
        st.header("Settings")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.20,
            max_value=0.95,
            value=float(config.CONFIDENCE_THRESHOLD),
            step=0.05,
        )
        hold_sec = st.slider(
            "Hold Duration (sec)",
            min_value=0.5,
            max_value=3.0,
            value=float(config.HOLD_DURATION_SEC),
            step=0.1,
        )
        st.markdown("---")
        st.markdown(f"**Active Model:** {meta.get('best_model_name')}")
        st.markdown(f"**Classes:** {len(labels)} (`0-9`, `A-Z`)")

    if "upload_sentence" not in st.session_state:
        st.session_state.upload_sentence = ""

    tab_live, tab_upload = st.tabs(["Live Webcam", "Upload Image"])

    # -----------------------------------------------------------------------
    # Tab 1: Live Webcam via streamlit-webrtc
    # -----------------------------------------------------------------------
    with tab_live:
        col_cam, col_ctrl = st.columns([2, 1])
        with col_cam:
            ctx = webrtc_streamer(
                key="asl-live-webrtc",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=lambda: ASLVideoProcessor(
                    model, scaler, labels, model_type
                ),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

        with col_ctrl:
            st.subheader("Live Prediction & Word Builder")
            pred_placeholder = st.empty()
            text_placeholder = st.empty()

            if ctx.video_processor:
                ctx.video_processor.confidence_threshold = conf_threshold
                ctx.video_processor.hold_duration = hold_sec

                with ctx.video_processor.lock:
                    cur_lbl = ctx.video_processor.current_label
                    cur_conf = ctx.video_processor.current_conf
                    cur_text = ctx.video_processor.built_text

                if cur_lbl:
                    pred_placeholder.metric("Predicted Sign", cur_lbl, f"{cur_conf * 100:.1f}%")
                else:
                    pred_placeholder.metric("Predicted Sign", "-", "Waiting for hand")
                text_placeholder.text_area("Built Text", value=cur_text, height=110, disabled=True)

                b1, b2, b3, b4 = st.columns(4)
                if b1.button("Space", key="live_space"):
                    with ctx.video_processor.lock:
                        ctx.video_processor.built_text += " "
                if b2.button("Back", key="live_back"):
                    with ctx.video_processor.lock:
                        ctx.video_processor.built_text = ctx.video_processor.built_text[:-1]
                if b3.button("Clear", key="live_clear"):
                    with ctx.video_processor.lock:
                        ctx.video_processor.built_text = ""
                if b4.button("Speak", key="live_speak"):
                    with ctx.video_processor.lock:
                        to_speak = ctx.video_processor.built_text
                    err = speak_text(to_speak)
                    if err:
                        st.warning(err)
            else:
                st.info("Click START above to enable your webcam.")

    # -----------------------------------------------------------------------
    # Tab 2: Image Upload
    # -----------------------------------------------------------------------
    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a hand sign image",
            type=["jpg", "jpeg", "png", "bmp"],
        )

        col_img, col_res = st.columns([1, 1])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            img_rgb = np.array(pil_img)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            mp_hands = mp.solutions.hands
            mp_draw = mp.solutions.drawing_utils
            with mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=config.MP_MAX_NUM_HANDS,
                min_detection_confidence=config.MP_MIN_DETECTION_CONFIDENCE,
            ) as hands:
                results = hands.process(img_rgb)

            annotated_rgb = img_rgb.copy()
            if not results.multi_hand_landmarks:
                with col_img:
                    st.image(annotated_rgb, caption="Uploaded Image", use_container_width=True)
                with col_res:
                    st.warning("No hand detected in the uploaded image. Try a clearer, well-lit image.")
            else:
                for hand_lms in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(annotated_rgb, hand_lms, mp_hands.HAND_CONNECTIONS)

                features = landmarks_from_mediapipe_results(results)
                probs = predict_proba_single(features, model, scaler, model_type)
                top3_idx = np.argsort(probs)[::-1][:3]
                best_lbl = labels[int(top3_idx[0])]
                best_conf = float(probs[int(top3_idx[0])])

                with col_img:
                    st.image(annotated_rgb, caption="Detected Hand Landmarks", use_container_width=True)

                with col_res:
                    st.metric("Predicted Sign", best_lbl, f"{best_conf * 100:.1f}% confidence")
                    st.progress(min(1.0, max(0.0, best_conf)))

                    st.subheader("Top-3 Predictions")
                    for idx in top3_idx:
                        lbl = labels[int(idx)]
                        p = float(probs[int(idx)])
                        st.write(f"- **{lbl}**: {p * 100:.2f}%")

                    if st.button(f"Append '{best_lbl}' to Sentence"):
                        st.session_state.upload_sentence += best_lbl

        st.markdown("---")
        st.subheader("Word Builder")
        st.session_state.upload_sentence = st.text_input(
            "Built Sentence",
            value=st.session_state.upload_sentence,
        )
        u1, u2, u3, u4 = st.columns(4)
        if u1.button("Add Space", key="up_space"):
            st.session_state.upload_sentence += " "
            st.rerun()
        if u2.button("Backspace", key="up_back"):
            st.session_state.upload_sentence = st.session_state.upload_sentence[:-1]
            st.rerun()
        if u3.button("Clear", key="up_clear"):
            st.session_state.upload_sentence = ""
            st.rerun()
        if u4.button("Speak Sentence", key="up_speak"):
            err = speak_text(st.session_state.upload_sentence)
            if err:
                st.warning(err)


if __name__ == "__main__":
    main()
