import time

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.database.db import format_db_error, update_student_biometrics
from src.pipelines.face_pipeline import get_face_embeddings, train_classifier
from src.pipelines.voice_pipeline import get_voice_embedding


@st.dialog("Update Face & Voice")
def update_biometrics_dialog():
    student = st.session_state.student_data
    student_id = student["student_id"]

    has_face = bool(student.get("face_embedding"))
    has_voice = bool(student.get("voice_embedding"))

    s1, s2 = st.columns(2)
    with s1:
        st.info(f"Face ID: {'✅ Saved' if has_face else '❌ Not set'}")
    with s2:
        st.info(f"Voice Profile: {'✅ Saved' if has_voice else '❌ Not set'}")

    st.write("Take a new photo or record your voice to add or update your profile.")

    new_photo = st.camera_input("Update Face Photo (optional)", key="update_face_cam")
    new_audio = st.audio_input("Add or Update Voice (optional)", key="update_voice_audio")

    if st.button("Save Changes", type="primary", width="stretch"):
        if new_photo is None and new_audio is None:
            st.warning("Please take a photo or record your voice first.")
            return

        face_emb = None
        voice_emb = None

        if new_photo is not None:
            img = np.array(ImageOps.exif_transpose(Image.open(new_photo)).convert("RGB"))
            encodings = get_face_embeddings(img)
            if len(encodings) == 0:
                st.warning("No face found in the photo. Please try again with good lighting.")
                return
            if len(encodings) > 1:
                st.warning("Multiple faces found. Please take a photo with only you in frame.")
                return
            face_emb = encodings[0].tolist()

        if new_audio is not None:
            voice_emb = get_voice_embedding(new_audio.getvalue())
            if voice_emb is None:
                return

        try:
            with st.spinner("Saving your profile..."):
                updated = update_student_biometrics(
                    student_id,
                    face_embedding=face_emb,
                    voice_embedding=voice_emb,
                )
            if updated:
                st.session_state.student_data = updated
                if face_emb is not None:
                    train_classifier()
                st.toast("Face & Voice profile updated!")
                time.sleep(0.8)
                st.rerun()
            else:
                st.error("Could not find your student record to update.")
        except Exception as e:
            st.error(f"Update failed: {format_db_error(e)}")
