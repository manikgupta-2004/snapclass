from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np
import io
import librosa
import streamlit as st


@st.cache_resource
def load_voice_encoder():
    return VoiceEncoder()


def _has_audio_signal(wav: np.ndarray, min_samples: int = 1600) -> bool:
    return wav is not None and len(wav) >= min_samples and float(np.max(np.abs(wav))) >= 1e-4


def get_voice_embedding(audio_bytes):
    if not audio_bytes:
        return None

    try:
        encoder = load_voice_encoder()

        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)
        if not _has_audio_signal(audio, min_samples=int(sr * 0.3)):
            st.warning("No clear speech detected in the recording. Please speak clearly and try again.")
            return None

        wav = preprocess_wav(audio)
        if not _has_audio_signal(wav, min_samples=int(sr * 0.2)):
            st.warning("Recording was too quiet or short. Please speak clearly and try again.")
            return None

        embedding = encoder.embed_utterance(wav)
        if np.isnan(embedding).any():
            st.warning("Could not extract a valid voice signature. Please record again.")
            return None

        return embedding.tolist()
    except Exception as e:
        st.error(f"Voice recognition error: {e}")
        return None


def identify_speaker(new_embedding, candidates_dict, threshold=0.65):
    if new_embedding is None or not candidates_dict:
        return None, 0.0

    new_vec = np.asarray(new_embedding, dtype=np.float64)
    new_norm = float(np.linalg.norm(new_vec))
    if new_norm == 0.0 or np.isnan(new_vec).any():
        return None, 0.0

    best_sid = None
    best_score = -1.0

    for sid, stored_embedding in candidates_dict.items():
        if stored_embedding is not None and len(stored_embedding) > 0:
            stored_vec = np.asarray(stored_embedding, dtype=np.float64)
            if len(stored_vec) != len(new_vec) or np.isnan(stored_vec).any():
                continue
            stored_norm = float(np.linalg.norm(stored_vec))
            if stored_norm == 0.0:
                continue
            similarity = float(np.dot(new_vec, stored_vec) / (new_norm * stored_norm))
            if similarity > best_score:
                best_score = similarity
                best_sid = sid

    if best_score >= threshold:
        return best_sid, best_score

    return None, best_score


def process_bulk_audio(audio_bytes, candidates_dict, threshold=0.65):
    if not audio_bytes or not candidates_dict:
        return {}

    try:
        encoder = load_voice_encoder()

        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)
        if not _has_audio_signal(audio, min_samples=int(sr * 0.3)):
            st.warning("No speech detected in classroom audio.")
            return {}

        segments = librosa.effects.split(audio, top_db=30)
        identified_results = {}

        for start, end in segments:
            if (end - start) < sr * 0.5:
                continue
            segment_audio = audio[start:end]
            if not _has_audio_signal(segment_audio, min_samples=int(sr * 0.3)):
                continue

            wav = preprocess_wav(segment_audio)
            if not _has_audio_signal(wav, min_samples=int(sr * 0.2)):
                continue

            embedding = encoder.embed_utterance(wav)
            if np.isnan(embedding).any():
                continue

            sid, score = identify_speaker(embedding, candidates_dict, threshold)

            if sid is not None:
                if sid not in identified_results or score > identified_results[sid]:
                    identified_results[sid] = float(score)

        return identified_results
    except Exception as e:
        st.error(f"Bulk audio processing error: {e}")
        return {}
