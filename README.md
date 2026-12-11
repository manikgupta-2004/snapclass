# SnapClass — Faster AI Attendance

SnapClass is a Streamlit-based classroom attendance web application that automates roll call using **Face Recognition (`dlib` + `scikit-learn`)** and **Voice Recognition (`resemblyzer` + `librosa`)**, backed by **Supabase (PostgreSQL)**.

---

## Features

### Teacher Portal
- **Password Authentication**: Register and log in with `bcrypt`-hashed passwords.
- **Subject Management**: Create courses (`subject_code`, `name`, `section`), view student/session stats, and share enrollment links & QR codes (`segno`) via `?join-code=<code>`.
- **AI Face Attendance**: Capture classroom snapshots via camera or upload multiple photos, run face detection and 128-D `dlib` face-embedding classification (`SVC` + Euclidean distance threshold), review detected Present/Absent results, and save attendance logs.
- **AI Voice Attendance**: Record classroom audio (`st.audio_input`), segment speech with `librosa.effects.split`, match speakers against enrolled student voice embeddings (`resemblyzer` cosine similarity), review results, and save attendance logs.
- **Attendance Records**: View session-by-session attendance summaries across all courses.

### Student Portal
- **FaceID Login & Registration**: Log in instantaneously via webcam face recognition, or register a new student profile with a face snapshot and optional voice enrollment.
- **Subject Enrollment & Tracking**: Join courses manually by subject code or automatically via QR code / invite link (`?join-code=<code>`), unenroll from courses, and track attended vs. total classes per subject.

---

## Project Structure

```text
snapclass/
├── .streamlit/
│   ├── config.toml                  # Light theme & SnapClass brand palette
│   └── secrets.toml                 # Local Supabase credentials (ignored by Git)
├── app.py                           # App entrypoint & query-param auto-enroll routing
├── requirements.txt                 # Python dependencies
├── README.md
└── src/
    ├── components/
    │   ├── dialog_add_photo.py      # Camera / multi-photo upload dialog
    │   ├── dialog_attendance_results.py
    │   ├── dialog_auto_enroll.py    # QR / ?join-code quick enrollment dialog
    │   ├── dialog_create_subject.py
    │   ├── dialog_enroll.py
    │   ├── dialog_share_subject.py  # Invite link & QR code generator
    │   ├── dialog_voice_attendance.py
    │   ├── footer.py
    │   ├── header.py
    │   └── subject_card.py
    ├── database/
    │   ├── config.py                # Supabase client initialization
    │   └── db.py                    # Database CRUD helpers & error formatting
    ├── pipelines/
    │   ├── face_pipeline.py         # dlib face embeddings & SVC classifier
    │   └── voice_pipeline.py        # Resemblyzer voice embeddings & speaker matching
    ├── screens/
    │   ├── home_screen.py           # Student / Teacher portal landing screen
    │   ├── student_screen.py        # FaceID login, registration & student dashboard
    │   └── teacher_screen.py        # Teacher auth, AI attendance, subjects & records
    └── ui/
        └── base_layout.py           # Custom CSS styling & typography
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/manikgupta-2004/snapclass-byManik.git
cd snapclass-byManik
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Supabase Secrets
Create `.streamlit/secrets.toml` with your Supabase project URL and API key:
```toml
SUPABASE_URL = "https://your-project-id.supabase.co"
SUPABASE_KEY = "your-supabase-anon-or-publishable-key"
```

### 4. Supabase Database Tables
Ensure your Supabase `public` schema contains the following tables (with appropriate RLS policies or role privileges for the `anon` key):
- `teachers` (`teacher_id`, `username`, `password`, `name`)
- `students` (`student_id`, `name`, `face_embedding`, `voice_embedding`)
- `subjects` (`subject_id`, `subject_code`, `name`, `section`, `teacher_id`)
- `subject_students` (`student_id`, `subject_id`)
- `attendance_logs` (`student_id`, `subject_id`, `timestamp`, `is_present`)

### 5. Run the App
```bash
streamlit run app.py
```

---

## Tech Stack
- **Frontend**: Streamlit
- **Face Recognition**: `dlib-bin`, `face_recognition_models`, `scikit-learn`, `Pillow`, `NumPy`
- **Voice Recognition**: `Resemblyzer`, `librosa`, `soundfile`
- **Database & Auth**: Supabase (`supabase`), `bcrypt`
- **QR Codes & Data**: `segno`, `pandas`
