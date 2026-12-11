import streamlit as st

from src.database.db import create_attendance, format_db_error


def show_attendance_result(df, logs):
    st.write("Review and toggle any student's attendance before confirming.")

    editor_df = df.copy()
    if "Present" not in editor_df.columns:
        editor_df["Present"] = editor_df["Status"].astype(str).str.contains("Present", na=False)
        editor_df = editor_df.drop(columns=["Status"], errors="ignore")

    ts_key = logs[0]["timestamp"] if logs else "empty"
    editor_key = f"attendance_editor_{ts_key}_{len(editor_df)}"

    edited_df = st.data_editor(
        editor_df,
        key=editor_key,
        hide_index=True,
        width="stretch",
        disabled=["Name", "ID", "Source"],
        column_config={
            "Present": st.column_config.CheckboxColumn(
                "Present",
                help="Check to mark student present; uncheck to mark absent.",
                default=False,
            )
        },
    )

    present_count = int(edited_df["Present"].sum()) if not edited_df.empty else 0
    st.caption(f"Marked Present: **{present_count} / {len(edited_df)}** students")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Discard", width="stretch"):
            st.session_state.voice_attendance_results = None
            st.session_state.attendance_images = []
            st.rerun()

    with col2:
        if st.button("Confirm & Save", width="stretch", type="primary"):
            if not logs:
                st.warning("No attendance records to save.")
                return

            presence_by_id = {
                int(row["ID"]): bool(row["Present"])
                for _, row in edited_df.iterrows()
            }
            updated_logs = [
                {
                    **log,
                    "is_present": presence_by_id.get(
                        int(log["student_id"]),
                        bool(log.get("is_present", False)),
                    ),
                }
                for log in logs
            ]

            try:
                create_attendance(updated_logs)
                st.toast("Attendance taken")
                st.session_state.attendance_images = []
                st.session_state.voice_attendance_results = None
                st.rerun()
            except Exception as e:
                st.error(f"Sync failed: {format_db_error(e)}")


@st.dialog("Attendance Reports")
def attendance_result_dialog(df, logs):
    show_attendance_result(df, logs)
