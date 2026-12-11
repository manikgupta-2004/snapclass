import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import ImageOps

from src.components.dialog_add_photo import add_photos_dialog
from src.components.dialog_attendance_results import attendance_result_dialog
from src.components.dialog_create_subject import create_subject_dialog
from src.components.dialog_share_subject import share_subject_dialog
from src.components.dialog_subject_students import subject_students_dialog
from src.components.dialog_teacher_settings import teacher_settings_dialog
from src.components.dialog_voice_attendance import voice_attendance_dialog
from src.components.footer import footer_dashboard
from src.components.header import header_dashboard
from src.components.subject_card import subject_card
from src.database.db import (
    check_teacher_exists,
    create_teacher,
    format_db_error,
    get_attendance_for_teacher,
    get_enrolled_students_for_subject,
    get_teacher_subjects,
    teacher_login,
)
from src.pipelines.face_pipeline import predict_attendance
from src.ui.base_layout import style_background_dashboard, style_base_layout


def teacher_screen():
    style_background_dashboard()
    style_base_layout()

    if "teacher_data" in st.session_state:
        teacher_dashboard()
    elif "teacher_login_type" not in st.session_state or st.session_state.teacher_login_type == "login":
        teacher_screen_login()
    elif st.session_state.teacher_login_type == "register":
        teacher_screen_register()


def teacher_dashboard():
    teacher_data = st.session_state.teacher_data
    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()
    with c2:
        st.subheader(f"Welcome, {teacher_data['name']} ")
        b_set, b_out = st.columns(2)
        with b_set:
            if st.button(
                "Settings",
                type="primary",
                key="teacher_settings_btn",
                width="stretch",
                icon=":material/settings:",
            ):
                teacher_settings_dialog()
        with b_out:
            if st.button(
                "Logout",
                type="secondary",
                key="teacher_logout_btn",
                width="stretch",
                shortcut="control+backspace",
            ):
                for key in (
                    "teacher_data",
                    "user_role",
                    "attendance_images",
                    "voice_attendance_results",
                    "current_teacher_tab",
                ):
                    st.session_state.pop(key, None)
                st.session_state["is_logged_in"] = False
                st.rerun()

    st.space()

    if "current_teacher_tab" not in st.session_state:
        st.session_state.current_teacher_tab = "take_attendance"
    tab1, tab2, tab3 = st.columns(3)

    with tab1:
        type1 = "primary" if st.session_state.current_teacher_tab == "take_attendance" else "tertiary"
        if st.button("Take Attendance", type=type1, width="stretch", icon=":material/ar_on_you:"):
            st.session_state.current_teacher_tab = "take_attendance"
            st.rerun()

    with tab2:
        type2 = "primary" if st.session_state.current_teacher_tab == "manage_subjects" else "tertiary"
        if st.button("Manage Subjects", type=type2, width="stretch", icon=":material/book_ribbon:"):
            st.session_state.current_teacher_tab = "manage_subjects"
            st.rerun()

    with tab3:
        type3 = "primary" if st.session_state.current_teacher_tab == "attendance_records" else "tertiary"
        if st.button("Attendance Records", type=type3, width="stretch", icon=":material/cards_stack:"):
            st.session_state.current_teacher_tab = "attendance_records"
            st.rerun()

    st.divider()

    if st.session_state.current_teacher_tab == "take_attendance":
        teacher_tab_take_attendance()
    elif st.session_state.current_teacher_tab == "manage_subjects":
        teacher_tab_manage_subjects()
    elif st.session_state.current_teacher_tab == "attendance_records":
        teacher_tab_attendance_records()

    footer_dashboard()


def teacher_tab_take_attendance():
    teacher_id = st.session_state.teacher_data["teacher_id"]
    st.header("Take AI Attendance")

    if "attendance_images" not in st.session_state:
        st.session_state.attendance_images = []

    try:
        subjects = get_teacher_subjects(teacher_id)
    except Exception as e:
        st.error(f"Could not load subjects: {format_db_error(e)}")
        return

    if not subjects:
        st.warning("You haven't created any subjects yet! Please create one in Manage Subjects to begin.")
        return

    subject_options = {f"{s['name']} - {s['subject_code']}": s["subject_id"] for s in subjects}

    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")

    with col1:
        selected_subject_label = st.selectbox("Select Subject", options=list(subject_options.keys()))

    with col2:
        if st.button("Add Photos", type="primary", icon=":material/photo_prints:", width="stretch"):
            add_photos_dialog()

    selected_subject_id = subject_options[selected_subject_label]

    st.divider()

    if st.session_state.attendance_images:
        st.header("Added Photos")
        gallery_cols = st.columns(4)

        for idx, img in enumerate(st.session_state.attendance_images):
            with gallery_cols[idx % 4]:
                st.image(img, width="stretch", caption=f"Photo {idx + 1}")

    has_photos = bool(st.session_state.attendance_images)
    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button(
            "Clear all photos",
            width="stretch",
            type="tertiary",
            icon=":material/delete:",
            disabled=not has_photos,
        ):
            st.session_state.attendance_images = []
            st.rerun()

    with c2:
        if st.button(
            "Run Face Analysis",
            width="stretch",
            type="secondary",
            icon=":material/analytics:",
            disabled=not has_photos,
        ):
            with st.spinner("Deep scanning classroom photos..."):
                try:
                    enrolled_students = get_enrolled_students_for_subject(selected_subject_id)
                except Exception as e:
                    st.error(f"Face analysis failed: {format_db_error(e)}")
                    enrolled_students = None

                if enrolled_students is not None:
                    if not enrolled_students:
                        st.warning("No students enrolled in this course")
                    else:
                        candidate_students = [
                            node["students"] for node in enrolled_students if node.get("students")
                        ]
                        all_detected_ids = {}
                        scan_ok = True

                        try:
                            for idx, img in enumerate(st.session_state.attendance_images):
                                upright_img = ImageOps.exif_transpose(img).convert("RGB")
                                img_np = np.array(upright_img)
                                detected, _, _ = predict_attendance(
                                    img_np, candidate_students=candidate_students
                                )

                                if detected:
                                    for sid in detected.keys():
                                        student_id = int(sid)
                                        all_detected_ids.setdefault(student_id, []).append(
                                            f"Photo {idx + 1}"
                                        )
                        except Exception as e:
                            st.error(f"Face analysis failed: {format_db_error(e)}")
                            scan_ok = False

                        if scan_ok:
                            results, attendance_to_log = [], []
                            current_timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

                            for student in candidate_students:
                                sources = all_detected_ids.get(int(student["student_id"]), [])
                                is_present = len(sources) > 0

                                results.append(
                                    {
                                        "Name": student["name"],
                                        "ID": student["student_id"],
                                        "Source": ", ".join(sources) if is_present else "-",
                                        "Status": "✅ Present" if is_present else "❌ Absent",
                                    }
                                )

                                attendance_to_log.append(
                                    {
                                        "student_id": student["student_id"],
                                        "subject_id": selected_subject_id,
                                        "timestamp": current_timestamp,
                                        "is_present": bool(is_present),
                                    }
                                )

                            if results:
                                attendance_result_dialog(pd.DataFrame(results), attendance_to_log)
                            else:
                                st.warning("No valid enrolled student profiles found in this course.")

    with c3:
        if st.button("Use Voice Attendance", type="primary", width="stretch", icon=":material/mic:"):
            voice_attendance_dialog(selected_subject_id)


def teacher_tab_manage_subjects():
    teacher_id = st.session_state.teacher_data["teacher_id"]
    col1, col2 = st.columns(2)
    with col1:
        st.header("Manage Subjects", width="stretch")

    with col2:
        if st.button("Create New Subject", width="stretch"):
            create_subject_dialog(teacher_id)

    try:
        subjects = get_teacher_subjects(teacher_id)
    except Exception as e:
        st.error(f"Could not load subjects: {format_db_error(e)}")
        return

    if subjects:
        for sub in subjects:
            stats = [
                ("🫂", "Students", sub["total_students"]),
                ("🕰️", "Classes", sub["total_classes"]),
            ]

            def card_actions(s=sub):
                b1, b2 = st.columns(2)
                with b1:
                    share_key = f"share_{s.get('subject_id', s['subject_code'])}"
                    if st.button(
                        f"Share Code: {s['name']}",
                        key=share_key,
                        width="stretch",
                        icon=":material/share:",
                    ):
                        share_subject_dialog(s["name"], s["subject_code"])
                with b2:
                    stu_key = f"students_{s.get('subject_id', s['subject_code'])}"
                    if st.button(
                        f"View Students ({s['total_students']})",
                        key=stu_key,
                        type="secondary",
                        width="stretch",
                        icon=":material/group:",
                    ):
                        subject_students_dialog(s["subject_id"], s["name"], s["subject_code"])
                st.space()

            subject_card(
                name=sub["name"],
                code=sub["subject_code"],
                section=sub["section"],
                stats=stats,
                footer_callback=card_actions,
            )
    else:
        st.info("No subjects found. Create one above.")


def teacher_tab_attendance_records():
    st.header("Attendance Records")

    teacher_id = st.session_state.teacher_data["teacher_id"]

    try:
        records = get_attendance_for_teacher(teacher_id)
    except Exception as e:
        st.error(f"Could not load attendance records: {format_db_error(e)}")
        return

    if not records:
        st.info("No attendance records found yet.")
        return

    data = []

    for r in records:
        ts = r.get("timestamp")
        subj = r.get("subjects") or {}
        stu = r.get("students") or {}
        is_present = bool(r.get("is_present", False))
        formatted_time = "N/A"
        if ts:
            try:
                formatted_time = datetime.fromisoformat(ts).strftime("%Y-%m-%d %I:%M %p")
            except ValueError:
                formatted_time = str(ts)

        data.append(
            {
                "ts_group": ts.split(".")[0] if ts else "",
                "Time": formatted_time,
                "subject_id": subj.get("subject_id"),
                "Subject": subj.get("name", "Unknown"),
                "Subject Code": subj.get("subject_code", "-"),
                "Student ID": r.get("student_id"),
                "Student Name": stu.get("name") or f"Student #{r.get('student_id')}",
                "is_present": is_present,
                "Status": "Present" if is_present else "Absent",
                "Status Display": "✅ Present" if is_present else "❌ Absent",
            }
        )

    df = pd.DataFrame(data)

    subject_choices = ["All Subjects"] + sorted(
        {f"{row['Subject']} ({row['Subject Code']})" for _, row in df.iterrows()}
    )
    selected_filter = st.selectbox("Filter by Subject", options=subject_choices)

    if selected_filter != "All Subjects":
        filtered_df = df[
            (df["Subject"] + " (" + df["Subject Code"] + ")") == selected_filter
        ]
    else:
        filtered_df = df

    summary = (
        filtered_df.groupby(["ts_group", "Time", "subject_id", "Subject", "Subject Code"], dropna=False)
        .agg(
            Present_Count=("is_present", "sum"),
            Total_Count=("is_present", "count"),
        )
        .reset_index()
        .sort_values(by="ts_group", ascending=False)
    )

    summary["Attendance Stats"] = (
        "✅ "
        + summary["Present_Count"].astype(str)
        + " / "
        + summary["Total_Count"].astype(str)
        + " Students"
    )

    display_df = summary[["Time", "Subject", "Subject Code", "Attendance Stats"]]
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Student-by-Student Details")

    session_options = {}
    for _, row in summary.iterrows():
        label = f"{row['Time']} — {row['Subject']} ({row['Subject Code']})"
        session_options[label] = (row["ts_group"], row["subject_id"], row["Subject Code"])

    selected_session_label = st.selectbox(
        "Select a class session to view students",
        options=list(session_options.keys()),
    )
    sel_ts, sel_sub_id, sel_code = session_options[selected_session_label]

    session_df = filtered_df[
        (filtered_df["ts_group"] == sel_ts) & (filtered_df["subject_id"] == sel_sub_id)
    ].sort_values(by="Student Name")

    st.dataframe(
        session_df[["Student Name", "Student ID", "Status Display"]].rename(
            columns={"Status Display": "Status"}
        ),
        width="stretch",
        hide_index=True,
    )

    dl_col1, dl_col2 = st.columns(2)
    export_cols = ["Time", "Subject", "Subject Code", "Student ID", "Student Name", "Status"]

    with dl_col1:
        session_csv = session_df[export_cols].to_csv(index=False).encode("utf-8")
        safe_date = (sel_ts or "session").replace(":", "-")
        st.download_button(
            "Download Session CSV",
            data=session_csv,
            file_name=f"{sel_code}_{safe_date}_attendance.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )

    with dl_col2:
        all_csv = (
            filtered_df.sort_values(by=["ts_group", "Student Name"], ascending=[False, True])[export_cols]
            .to_csv(index=False)
            .encode("utf-8")
        )
        st.download_button(
            "Download All Records CSV",
            data=all_csv,
            file_name="snapclass_attendance_records.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )


def login_teacher(username, password):
    username = (username or "").strip()
    if not username or not password:
        return False, "Please enter both username and password."

    try:
        teacher = teacher_login(username, password)
    except Exception as e:
        return False, f"Login error: {format_db_error(e)}"

    if teacher:
        st.session_state.user_role = "teacher"
        st.session_state.teacher_data = teacher
        st.session_state.is_logged_in = True
        return True, ""

    return False, "Invalid username and password combo"


def teacher_screen_login():
    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")

    with c1:
        header_dashboard()
    with c2:
        if st.button("Go back to Home", type="secondary", key="teacher_login_back_btn", shortcut="control+backspace"):
            st.session_state["login_type"] = None
            st.rerun()

    st.header("Login using password", text_alignment="center")
    st.space()
    st.space()

    teacher_username = st.text_input("Enter username", placeholder="ananyaroy")
    teacher_pass = st.text_input("Enter password", type="password", placeholder="Enter password")

    st.divider()

    btnc1, btnc2 = st.columns(2)

    with btnc1:
        if st.button("Login", icon=":material/passkey:", shortcut="control+enter", width="stretch"):
            ok, err_msg = login_teacher(teacher_username, teacher_pass)
            if ok:
                st.toast("Welcome back!", icon="👋")
                time.sleep(1)
                st.rerun()
            else:
                st.error(err_msg)

    with btnc2:
        if st.button("Register Instead", type="primary", icon=":material/passkey:", width="stretch"):
            st.session_state.teacher_login_type = "register"
            st.rerun()

    footer_dashboard()


def register_teacher(teacher_username, teacher_name, teacher_pass, teacher_pass_confirm):
    teacher_username = (teacher_username or "").strip()
    teacher_name = (teacher_name or "").strip()

    if not teacher_username or not teacher_name or not teacher_pass:
        return False, "All Fields are required!"
    if teacher_pass != teacher_pass_confirm:
        return False, "Password doesn't match"

    try:
        if check_teacher_exists(teacher_username):
            return False, "Username already taken"
        create_teacher(teacher_username, teacher_pass, teacher_name)
        return True, "Successfully Created! Login Now"
    except Exception as e:
        return False, f"Registration failed: {format_db_error(e)}"


def teacher_screen_register():
    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()
    with c2:
        if st.button("Go back to Home", type="secondary", key="teacher_reg_back_btn", shortcut="control+backspace"):
            st.session_state["login_type"] = None
            st.rerun()

    st.header("Register your teacher profile")

    st.space()
    st.space()

    teacher_username = st.text_input("Enter username", placeholder="ananyaroy")
    teacher_name = st.text_input("Enter name", placeholder="Ananya Roy")
    teacher_pass = st.text_input("Enter password", type="password", placeholder="Enter password")
    teacher_pass_confirm = st.text_input("Confirm your password", type="password", placeholder="Enter password")

    st.divider()

    btnc1, btnc2 = st.columns(2)

    with btnc1:
        if st.button("Register now", icon=":material/passkey:", shortcut="control+enter", width="stretch"):
            success, message = register_teacher(teacher_username, teacher_name, teacher_pass, teacher_pass_confirm)
            if success:
                st.success(message)
                time.sleep(1.5)
                st.session_state.teacher_login_type = "login"
                st.rerun()
            else:
                st.error(message)

    with btnc2:
        if st.button("Login Instead", type="primary", icon=":material/passkey:", width="stretch"):
            st.session_state.teacher_login_type = "login"
            st.rerun()

    footer_dashboard()
