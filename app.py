import streamlit as st
import cv2
import numpy as np
from PIL import Image
from omr_utils import evaluate_sheet

st.set_page_config(page_title="OMR Self-Improvement Portal", layout="wide")

st.title("📄 OMR Self-Improvement Portal")
st.write("Upload your OMR sheet (PNG/JPG) to get instant evaluation and feedback.")

uploaded_files = st.file_uploader("Upload OMR Sheets", type=["png", "jpg", "jpeg"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.subheader(f"Results for: {uploaded_file.name}")

        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        evaluated_img, results, score = evaluate_sheet(image)

        st.image(cv2.cvtColor(evaluated_img, cv2.COLOR_BGR2RGB), caption="Evaluated OMR", use_column_width=True)
        st.write(f"**Score:** {score} / {len(results)}")

        feedback = []
        for q, res in results.items():
            if res["marked"] == res["correct"]:
                feedback.append(f"✅ Q{q+1}: Correct")
            else:
                feedback.append(f"❌ Q{q+1}: Marked {res['marked']}, Correct {res['correct']}")
        st.write("### Feedback")
        st.write("\n".join(feedback))
