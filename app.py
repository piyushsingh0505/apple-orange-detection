"""Minimal Streamlit interface for the classical fruit detector."""

from pathlib import Path
import re

import cv2
import streamlit as st

from detector import ImageInputError, decode_image, detect_objects


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "image"


st.set_page_config(page_title="Apple & Orange Detection", page_icon="🍎", layout="wide")
st.title("Apple & Orange Detection")
st.caption("Classical computer vision with OpenCV and NumPy")

uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        original = decode_image(uploaded.getvalue())
    except ImageInputError as exc:
        st.error(str(exc))
        st.stop()

    left, right = st.columns(2)
    with left:
        st.subheader("Original image")
        st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), width="stretch")

    if st.button("Detect Objects", type="primary"):
        result = detect_objects(original)
        output_path = OUTPUT_DIR / f"{safe_stem(uploaded.name)}_detected.png"
        success, encoded = cv2.imencode(".png", result["annotated_image"])
        if not success:
            st.error("Could not encode the processed image.")
            st.stop()
        output_path.write_bytes(encoded.tobytes())
        st.session_state["fruit_detection_result"] = {
            "result": result,
            "output_path": output_path,
            "input_name": uploaded.name,
        }

    saved = st.session_state.get("fruit_detection_result")
    if saved and saved["input_name"] == uploaded.name:
        result = saved["result"]
        with right:
            st.subheader("Detected image")
            st.image(cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB), width="stretch")

        count_cols = st.columns(3)
        count_cols[0].metric("Apples", result["apple_count"])
        count_cols[1].metric("Oranges", result["orange_count"])
        count_cols[2].metric("Total Objects", result["total_count"])
        st.download_button(
            "Download Processed Image",
            data=saved["output_path"].read_bytes(),
            file_name=saved["output_path"].name,
            mime="image/png",
        )
        st.caption(f"Saved automatically to `{saved['output_path'].relative_to(PROJECT_DIR)}`")
        if not result["detections"]:
            st.info("No fruit passed the color and shape filters. Try another image or adjust config.py thresholds.")
else:
    st.info("Upload a JPG, JPEG, or PNG image to begin.")

st.caption("Counts are estimates from adjustable color and shape rules; results depend on lighting, background, and overlap.")
