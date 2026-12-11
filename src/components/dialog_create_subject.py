import streamlit as st

from src.database.db import create_subject, format_db_error, get_subject_by_code


@st.dialog("Create New Subject")
def create_subject_dialog(teacher_id):
    st.write("Enter the details of new subject")
    sub_id = st.text_input("Subject Code", placeholder="CS101")
    sub_name = st.text_input("Subject Name", placeholder="Introduction to Computer Science")
    sub_section = st.text_input("Section", placeholder="A")

    if st.button("Create Subject Now", type="primary", width="stretch"):
        clean_code = (sub_id or "").strip().upper()
        clean_name = (sub_name or "").strip()
        clean_section = (sub_section or "").strip()

        if clean_code and clean_name and clean_section:
            try:
                if get_subject_by_code(clean_code):
                    st.error(
                        f"Subject code '{clean_code}' is already in use! "
                        "Please pick a different code (for example, CS101-A)."
                    )
                    return
                create_subject(clean_code, clean_name, clean_section, teacher_id)
                st.toast("Subject Created Successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {format_db_error(e)}")
        else:
            st.warning("Please fill all the fields")
