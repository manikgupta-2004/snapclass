import time

import streamlit as st

from src.database.db import (
    check_pass,
    delete_teacher_account,
    format_db_error,
    get_teacher_subjects,
    transfer_subject_to_teacher,
    update_teacher_profile,
)


def _clear_teacher_session():
    for key in (
        "teacher_data",
        "user_role",
        "attendance_images",
        "voice_attendance_results",
        "current_teacher_tab",
    ):
        st.session_state.pop(key, None)
    st.session_state["is_logged_in"] = False


@st.dialog("Account Settings")
def teacher_settings_dialog():
    teacher = st.session_state.teacher_data
    teacher_id = teacher["teacher_id"]

    tab_profile, tab_transfer, tab_delete = st.tabs(
        ["Update Profile", "Transfer Subject", "Delete Account"]
    )

    with tab_profile:
        st.write(f"Signed in as **{teacher['username']}**")
        new_name = st.text_input("Display Name", value=teacher.get("name") or "")
        new_pwd = st.text_input(
            "New Password (leave blank to keep current)",
            type="password",
            placeholder="Enter new password",
            key="settings_new_pwd",
        )
        confirm_pwd = st.text_input(
            "Confirm New Password",
            type="password",
            placeholder="Confirm new password",
            key="settings_confirm_pwd",
        )

        if st.button("Save Changes", type="primary", width="stretch", key="save_teacher_profile_btn"):
            clean_name = (new_name or "").strip()
            if not clean_name:
                st.warning("Display name cannot be empty.")
                return
            if new_pwd and new_pwd != confirm_pwd:
                st.error("New passwords do not match.")
                return
            if not new_pwd and confirm_pwd:
                st.error("Please enter the new password in both fields.")
                return

            try:
                updated = update_teacher_profile(
                    teacher_id,
                    new_name=clean_name,
                    new_password=new_pwd if new_pwd else None,
                )
                if updated:
                    st.session_state.teacher_data = updated
                    st.toast("Profile updated!")
                    time.sleep(0.8)
                    st.rerun()
                else:
                    st.error("Could not update profile.")
            except Exception as e:
                st.error(f"Update failed: {format_db_error(e)}")

    with tab_transfer:
        st.write("Hand over one of your subjects to another teacher account.")
        try:
            subjects = get_teacher_subjects(teacher_id)
        except Exception as e:
            st.error(f"Could not load subjects: {format_db_error(e)}")
            subjects = []

        if not subjects:
            st.info("You don't have any subjects to transfer.")
        else:
            sub_map = {f"{s['name']} ({s['subject_code']})": s["subject_id"] for s in subjects}
            selected_sub_label = st.selectbox(
                "Select Subject to Transfer",
                options=list(sub_map.keys()),
                key="transfer_subject_select",
            )
            target_username = st.text_input(
                "New Teacher's Username",
                placeholder="e.g. ananyaroy",
                key="transfer_target_username",
            )

            if st.button("Transfer Subject", type="primary", width="stretch", key="transfer_sub_btn"):
                clean_target = (target_username or "").strip()
                if not clean_target:
                    st.warning("Please enter the new teacher's username.")
                elif clean_target == teacher["username"]:
                    st.warning("This subject already belongs to your account.")
                else:
                    try:
                        target = transfer_subject_to_teacher(
                            sub_map[selected_sub_label],
                            clean_target,
                        )
                        st.toast(f"Transferred to {target['name']} ({target['username']})!")
                        time.sleep(0.8)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Transfer failed: {format_db_error(e)}")

    with tab_delete:
        st.warning(
            "Deleting your account will permanently remove your teacher profile and all subjects "
            "and attendance records you own (this also frees up your subject codes)."
        )
        confirm_delete_pwd = st.text_input(
            "Enter your current password to confirm",
            type="password",
            placeholder="Current password",
            key="delete_account_pwd",
        )

        if st.button(
            "Delete My Account",
            type="secondary",
            width="stretch",
            icon=":material/delete_forever:",
            key="confirm_delete_teacher_btn",
        ):
            if not confirm_delete_pwd:
                st.warning("Please enter your current password to confirm.")
            elif not check_pass(confirm_delete_pwd, teacher["password"]):
                st.error("Incorrect password. Account was not deleted.")
            else:
                try:
                    delete_teacher_account(teacher_id)
                    _clear_teacher_session()
                    st.toast("Account deleted.")
                    time.sleep(0.8)
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete failed: {format_db_error(e)}")
