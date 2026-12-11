import time

import streamlit as st

from src.database.db import (
    enroll_student_to_subject,
    format_db_error,
    get_subject_by_code,
    is_student_enrolled,
)


@st.dialog("Enroll in Subject")
def enroll_dialog():
    st.write("Enter the subject code provided by your teacher to enroll")
    join_code = st.text_input("Subject Code", placeholder="Eg. CS101")

    if st.button("Enroll now", type="primary", width="stretch"):
        clean_code = (join_code or "").strip()
        if clean_code:
            try:
                subject = get_subject_by_code(clean_code)
                if subject:
                    student_id = st.session_state.student_data["student_id"]
                    if is_student_enrolled(student_id, subject["subject_id"]):
                        st.warning("You are already enrolled in this program")
                    else:
                        enroll_student_to_subject(student_id, subject["subject_id"])
                        st.success("Successfully enrolled!")
                        time.sleep(1)
                        st.rerun()
                else:
                    st.error("Subject code not found! Please check the code and try again.")
            except Exception as e:
                st.error(f"Enrollment failed: {format_db_error(e)}")
        else:
            st.warning("Please enter a subject code")
