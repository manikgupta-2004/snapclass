import dlib
import numpy as np
import face_recognition_models
from sklearn.svm import SVC
import streamlit as st

from src.database.db import get_all_students


@st.cache_resource
def load_dlib_models():
    detector = dlib.get_frontal_face_detector()

    sp = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )

    facerec = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )

    return detector, sp, facerec


def _ensure_rgb_uint8(image_np):
    """Ensure image array is contiguous 8-bit 3-channel RGB for dlib."""
    arr = np.asarray(image_np)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def get_face_embeddings(image_np):
    detector, sp, facerec = load_dlib_models()
    rgb_img = _ensure_rgb_uint8(image_np)
    faces = detector(rgb_img, 1)

    encodings = []

    for face in faces:
        shape = sp(rgb_img, face)
        face_descriptor = facerec.compute_face_descriptor(rgb_img, shape, 1)  # 128-d embedding
        encodings.append(np.array(face_descriptor, dtype=np.float64))
    return encodings


def _build_model_data(student_records):
    """Build SVC classifier and embedding lookup from a list of student dicts."""
    if not student_records:
        return None

    X = []
    y = []

    for student in student_records:
        embedding = student.get("face_embedding")
        sid = student.get("student_id")
        if embedding is not None and len(embedding) == 128 and sid is not None:
            X.append(np.asarray(embedding, dtype=np.float64))
            y.append(int(sid))

    if len(X) == 0:
        return None

    clf = SVC(kernel="linear", class_weight="balanced")
    is_fitted = False

    if len(set(y)) >= 2:
        clf.fit(X, y)
        is_fitted = True

    return {"clf": clf, "is_fitted": is_fitted, "X": X, "y": y}


@st.cache_resource
def get_trained_model():
    student_db = get_all_students()
    return _build_model_data(student_db)


def train_classifier():
    get_trained_model.clear()
    model_data = get_trained_model()
    return bool(model_data)


def predict_attendance(class_image_np, candidate_students=None):
    encodings = get_face_embeddings(class_image_np)

    detected_student = {}
    if not encodings:
        return detected_student, [], 0

    if candidate_students is not None:
        model_data = _build_model_data(candidate_students)
    else:
        model_data = get_trained_model()

    if not model_data:
        return detected_student, [], len(encodings)

    clf = model_data["clf"]
    is_fitted = model_data["is_fitted"]
    X_train = model_data["X"]
    y_train = model_data["y"]

    all_students = sorted(list(set(y_train)))
    resemblance_threshold = 0.6

    for encoding in encodings:
        if len(all_students) >= 2 and is_fitted:
            predicted_id = int(clf.predict([encoding])[0])
        else:
            predicted_id = int(all_students[0])

        candidate_embs = [emb for emb, label in zip(X_train, y_train) if label == predicted_id]
        if not candidate_embs:
            continue

        best_match_score = min(float(np.linalg.norm(emb - encoding)) for emb in candidate_embs)

        if best_match_score <= resemblance_threshold:
            detected_student[predicted_id] = True

    return detected_student, all_students, len(encodings)
