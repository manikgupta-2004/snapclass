import time

import streamlit as st

from src.database.db import (
    enroll_student_to_subject,
    format_db_error,
    get_subject_by_code,
    is_student_enrolled,
)


@st.dialog("Quick Enrollment")
def auto_enroll_dialog(subject_code):
    student_id = st.session_state.student_data["student_id"]

    try:
        subject = get_subject_by_code(subject_code)
    except Exception as e:
        st.error(f"Could not look up subject: {format_db_error(e)}")
        if st.button("Close"):
            st.query_params.clear()
            st.rerun()
        return

    if not subject:
        st.error("Subject Code not found!")
        if st.button("Close"):
            st.query_params.clear()
            st.rerun()
        return

    try:
        already_enrolled = is_student_enrolled(student_id, subject["subject_id"])
    except Exception as e:
        st.error(f"Could not check enrollment: {format_db_error(e)}")
        return

    if already_enrolled:
        st.info("You're already enrolled!")
        if st.button("Got it!"):
            st.query_params.clear()
            st.rerun()
        return

    st.markdown(f"Would you like to enroll in **{subject['name']}**?")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("No thanks"):
            st.query_params.clear()
            st.rerun()
    with col2:
        if st.button("Yes enroll now!", type="primary", width="stretch"):
            try:
                enroll_student_to_subject(student_id, subject["subject_id"])
                st.success("Joined successfully!")
                st.query_params.clear()
                time.sleep(1.5)
                st.rerun()
            except Exception as e:
                st.error(f"Enrollment failed: {format_db_error(e)}")
