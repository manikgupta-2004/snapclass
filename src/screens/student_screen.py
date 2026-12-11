import io
import time

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.components.dialog_enroll import enroll_dialog
from src.components.dialog_update_biometrics import update_biometrics_dialog
from src.components.footer import footer_dashboard
from src.components.header import header_dashboard
from src.components.subject_card import subject_card
from src.database.db import (
    create_student,
    format_db_error,
    get_all_students,
    get_student_attendance,
    get_student_subjects,
    unenroll_student_to_subject,
)
from src.pipelines.face_pipeline import get_face_embeddings, predict_attendance, train_classifier
from src.pipelines.voice_pipeline import get_voice_embedding
from src.ui.base_layout import style_background_dashboard, style_base_layout


def student_dashboard():
    student_data = st.session_state.student_data
    student_id = student_data["student_id"]
    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()
    with c2:
        st.subheader(f"Welcome, {student_data['name']} ")
        if st.button("Logout", type="secondary", key="student_logout_btn", shortcut="control+backspace"):
            st.session_state["is_logged_in"] = False
            for k in ("user_role", "student_data", "student_auth_mode", "pending_reg_photo_bytes"):
                st.session_state.pop(k, None)
            st.rerun()

    st.space()

    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="center")
    with c1:
        st.header("Your Enrolled Subjects")
    with c2:
        if st.button("Enroll in Subject", type="primary", width="stretch", icon=":material/add:"):
            enroll_dialog()
    with c3:
        if st.button("Face & Voice", type="secondary", width="stretch", icon=":material/face:"):
            update_biometrics_dialog()

    st.divider()

    try:
        with st.spinner("Loading your enrolled subjects..."):
            subjects = get_student_subjects(student_id)
            logs = get_student_attendance(student_id)
    except Exception as e:
        st.error(f"Could not load your subjects: {format_db_error(e)}")
        footer_dashboard()
        return

    stats_map = {}

    for log in logs:
        sid = log["subject_id"]

        if sid not in stats_map:
            stats_map[sid] = {"total": 0, "attended": 0}

        stats_map[sid]["total"] += 1

        if log.get("is_present"):
            stats_map[sid]["attended"] += 1

    if not subjects:
        st.info("You haven't enrolled in any subjects yet. Click 'Enroll in Subject' above to join one!")
    else:
        total_classes_all = sum(stats_map.get(s["subjects"]["subject_id"], {}).get("total", 0) for s in subjects if s.get("subjects"))
        attended_all = sum(stats_map.get(s["subjects"]["subject_id"], {}).get("attended", 0) for s in subjects if s.get("subjects"))
        if total_classes_all > 0:
            overall_pct = (attended_all / total_classes_all) * 100
            summary_msg = (
                f"Overall Attendance: **{attended_all} / {total_classes_all}** classes "
                f"(**{overall_pct:.0f}%**)"
            )
            if overall_pct < 75:
                st.warning(f"⚠️ {summary_msg} — Below 75%!")
            else:
                st.info(f"📊 {summary_msg}")

        cols = st.columns(2)
        for i, sub_node in enumerate(subjects):
            sub = sub_node.get("subjects")
            if not sub:
                continue
            sid = sub["subject_id"]

            stats = stats_map.get(sid, {"total": 0, "attended": 0})
            total_cls = stats["total"]
            attended_cls = stats["attended"]
            pct = (attended_cls / total_cls) * 100 if total_cls > 0 else None
            pct_label = f"{pct:.0f}%" if pct is not None else "N/A"
            pct_icon = ("🟢" if pct >= 75 else "⚠️") if pct is not None else "📊"

            def card_footer(student_id=student_id, sid=sid, sub_name=sub["name"], pct=pct):
                if pct is not None and pct < 75:
                    st.warning(f"Low attendance ({pct:.0f}%) — try to stay above 75%!")
                if st.button(
                    "Unenroll from this course",
                    key=f"unenroll_{sid}",
                    type="tertiary",
                    width="stretch",
                    icon=":material/delete_forever:",
                ):
                    try:
                        unenroll_student_to_subject(student_id, sid)
                        st.toast(f"Unenrolled from {sub_name} successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not unenroll: {format_db_error(e)}")

            with cols[i % 2]:
                subject_card(
                    name=sub["name"],
                    code=sub["subject_code"],
                    section=sub["section"],
                    stats=[
                        ("📅", "Total", total_cls),
                        ("✅", "Attended", attended_cls),
                        (pct_icon, "Attendance", pct_label),
                    ],
                    footer_callback=card_footer,
                )
    footer_dashboard()


def _student_login_view():
    st.header("Login using FaceID", text_alignment="center")
    st.caption(
        "Look at the camera in good lighting and take a photo to log in. "
        "First time here? Click **New Student? Register** above."
    )

    photo_source = st.camera_input("Position your face in the center", key="student_login_cam")

    if not photo_source:
        return

    img = np.array(ImageOps.exif_transpose(Image.open(photo_source)).convert("RGB"))

    with st.spinner("AI is scanning..."):
        try:
            detected, _, num_faces = predict_attendance(img)
        except Exception as e:
            st.error(f"Face recognition unavailable: {format_db_error(e)}")
            return

        if num_faces == 0:
            st.warning("No face found! Please move into brighter light and click **Clear photo** to retry.")
            return
        if num_faces > 1:
            st.warning("Multiple faces found. Please make sure only you are in frame.")
            return

        if detected:
            student_id = list(detected.keys())[0]
            try:
                all_students = get_all_students()
            except Exception as e:
                st.error(f"Could not verify student profile: {format_db_error(e)}")
                return

            student = next((s for s in all_students if s["student_id"] == student_id), None)

            if student:
                st.session_state.is_logged_in = True
                st.session_state.user_role = "student"
                st.session_state.student_data = student
                st.session_state.pop("pending_reg_photo_bytes", None)
                st.toast(f"Welcome Back {student['name']}")
                time.sleep(1)
                st.rerun()
            else:
                train_classifier()

        st.session_state["pending_reg_photo_bytes"] = photo_source.getvalue()
        st.info(
            "Face not recognized! Click **Clear photo** to try again in better lighting, "
            "or register as a new student using this photo."
        )
        if st.button(
            "New Student? Register with this photo",
            type="primary",
            width="stretch",
            key="switch_to_register_btn",
            icon=":material/person_add:",
        ):
            st.session_state.student_auth_mode = "register"
            st.rerun()


def _student_register_view():
    st.header("Register Student Profile", text_alignment="center")
    st.caption("Enter your name, capture a clear face photo, and optionally add your voice.")

    with st.container(border=True):
        new_name = st.text_input("Enter your name", placeholder="E.g. Manik Gupta", key="student_reg_name")

        pending_bytes = st.session_state.get("pending_reg_photo_bytes")
        reg_photo_bytes = None

        if pending_bytes:
            st.image(pending_bytes, caption="Captured face photo", width=260)
            if st.button("Take a different photo", type="tertiary", key="retake_reg_photo_btn"):
                st.session_state.pop("pending_reg_photo_bytes", None)
                st.rerun()
            reg_photo_bytes = pending_bytes
        else:
            cam_photo = st.camera_input("Take a clear photo of your face", key="student_reg_cam")
            if cam_photo is not None:
                reg_photo_bytes = cam_photo.getvalue()

        st.subheader("Optional : Voice Enrollment")
        st.info("Record a short phrase so your teacher can also take attendance by voice.")

        audio_data = None
        try:
            audio_data = st.audio_input(
                "Record a short phrase like 'I am present, my name is Manik'",
                key="student_reg_audio",
            )
        except Exception:
            st.error("Audio input failed!")

        if st.button("Create Account", type="primary", width="stretch", key="student_create_account_btn"):
            clean_name = (new_name or "").strip()
            if not clean_name:
                st.warning("Please enter your name!")
                return
            if not reg_photo_bytes:
                st.warning("Please take a photo of your face first!")
                return

            with st.spinner("Creating profile..."):
                reg_img = np.array(
                    ImageOps.exif_transpose(Image.open(io.BytesIO(reg_photo_bytes))).convert("RGB")
                )
                encodings = get_face_embeddings(reg_img)
                if not encodings:
                    st.error("Couldn't detect your face clearly. Please retake in better lighting.")
                    return
                if len(encodings) > 1:
                    st.warning("Multiple faces found. Please take a photo with only you in frame.")
                    return

                face_emb = encodings[0].tolist()
                voice_emb = None
                if audio_data:
                    voice_emb = get_voice_embedding(audio_data.getvalue())

                try:
                    response_data = create_student(
                        clean_name,
                        face_embedding=face_emb,
                        voice_embedding=voice_emb,
                    )
                except Exception as e:
                    st.error(f"Could not create student profile: {format_db_error(e)}")
                    response_data = None

                if response_data:
                    try:
                        train_classifier()
                    except Exception:
                        pass
                    st.session_state.is_logged_in = True
                    st.session_state.user_role = "student"
                    st.session_state.student_data = response_data[0]
                    st.session_state.pop("pending_reg_photo_bytes", None)
                    st.toast(f"Profile Created! Hi {clean_name}!")
                    time.sleep(1)
                    st.rerun()


def student_screen():
    style_background_dashboard()
    style_base_layout()

    if "student_data" in st.session_state:
        student_dashboard()
        return

    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()
    with c2:
        if st.button("Go back to Home", type="secondary", key="student_home_back_btn", shortcut="control+backspace"):
            st.session_state["login_type"] = None
            for k in ("student_auth_mode", "pending_reg_photo_bytes"):
                st.session_state.pop(k, None)
            st.query_params.clear()
            st.rerun()

    if "student_auth_mode" not in st.session_state:
        st.session_state.student_auth_mode = "login"

    m1, m2 = st.columns(2)
    with m1:
        login_type = "primary" if st.session_state.student_auth_mode == "login" else "tertiary"
        if st.button(
            "Login with FaceID",
            type=login_type,
            width="stretch",
            key="student_mode_login",
            icon=":material/face:",
        ):
            st.session_state.student_auth_mode = "login"
            st.session_state.pop("pending_reg_photo_bytes", None)
            st.rerun()
    with m2:
        reg_type = "primary" if st.session_state.student_auth_mode == "register" else "tertiary"
        if st.button(
            "New Student? Register",
            type=reg_type,
            width="stretch",
            key="student_mode_register",
            icon=":material/person_add:",
        ):
            st.session_state.student_auth_mode = "register"
            st.rerun()

    st.space()

    if st.session_state.student_auth_mode == "login":
        _student_login_view()
    else:
        _student_register_view()

    footer_dashboard()
