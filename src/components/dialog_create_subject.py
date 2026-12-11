import streamlit as st

from src.database.db import create_subject, format_db_error


@st.dialog("Create New Subject")
def create_subject_dialog(teacher_id):
    st.write("Enter the details of new subject")
    sub_id = st.text_input("Subject Code", placeholder="CS101")
    sub_name = st.text_input("Subject Name", placeholder="Introduction to Computer Science")
    sub_section = st.text_input("Section", placeholder="A")

    if st.button("Create Subject Now", type="primary", width="stretch"):
        clean_code = (sub_id or "").strip()
        clean_name = (sub_name or "").strip()
        clean_section = (sub_section or "").strip()

        if clean_code and clean_name and clean_section:
            try:
                create_subject(clean_code, clean_name, clean_section, teacher_id)
                st.toast("Subject Created Successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {format_db_error(e)}")
        else:
            st.warning("Please fill all the fields")
