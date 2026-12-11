import streamlit as st

from src.database.db import (
    format_db_error,
    get_enrolled_students_for_subject,
    unenroll_student_to_subject,
)


@st.dialog("Enrolled Students")
def subject_students_dialog(subject_id, subject_name, subject_code):
    st.markdown(f"### {subject_name} (`{subject_code}`)")

    try:
        enrolled = get_enrolled_students_for_subject(subject_id)
    except Exception as e:
        st.error(f"Could not load students: {format_db_error(e)}")
        return

    students = [node.get("students") for node in enrolled if node.get("students")]
    students.sort(key=lambda s: str(s.get("name", "")).lower())

    if not students:
        st.info("No students enrolled in this subject yet.")
        return

    st.caption(f"Total enrolled: **{len(students)}**")

    for stu in students:
        sid = stu["student_id"]
        face_badge = "Face ✅" if stu.get("face_embedding") else "Face ❌"
        voice_badge = "Voice ✅" if stu.get("voice_embedding") else "Voice ❌"

        with st.container(border=True):
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            with c1:
                st.markdown(f"**{stu['name']}** (ID: `{sid}`)")
                st.caption(f"{face_badge} · {voice_badge}")
            with c2:
                if st.button(
                    "Remove",
                    key=f"remove_stu_{subject_id}_{sid}",
                    type="tertiary",
                    width="stretch",
                    icon=":material/person_remove:",
                ):
                    try:
                        unenroll_student_to_subject(sid, subject_id)
                        st.toast(f"Removed {stu['name']} from {subject_code}")
                        st.rerun(scope="fragment")
                    except Exception as e:
                        st.error(f"Could not remove student: {format_db_error(e)}")

    if st.button("Done", type="primary", width="stretch"):
        st.rerun()
