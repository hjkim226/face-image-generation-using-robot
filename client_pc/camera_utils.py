"""카메라 유틸: 웹캠 제어 및 MediaPipe 얼굴 인식."""

import os
import cv2
import numpy as np
import streamlit as st

from core_logic import CAPTURE_DIR, SuppressStderr

mp_face = None
HAVE_MEDIAPIPE = False
try:
    with SuppressStderr():
        import mediapipe as mp

        mp_face = mp.solutions.face_mesh.FaceMesh(
            refine_landmarks=True, max_num_faces=1
        )
        HAVE_MEDIAPIPE = True
except Exception:
    HAVE_MEDIAPIPE = False


def face_front_score(landmarks, w, h):
    pts = []
    for idx in [1, 33, 263, 61, 291]:
        lm = landmarks[idx]
        pts.append((lm.x * w, lm.y * h))
    pts = np.array(pts)

    nose = pts[0]
    l_eye, r_eye = pts[1], pts[2]
    l_mouth, r_mouth = pts[3], pts[4]

    score = 0.0
    score -= abs(l_eye[1] - r_eye[1])
    score -= abs(l_mouth[1] - r_mouth[1])
    score -= abs(np.linalg.norm(nose - l_eye) - np.linalg.norm(nose - r_eye))
    return score


def probe_cameras(max_devices: int = 6, preview_size=(260, 180)):
    cameras = []
    for idx in range(max_devices):
        with SuppressStderr():
            cap = cv2.VideoCapture(idx)
        if not cap or not cap.isOpened():
            continue

        frame = None
        for _ in range(5):
            ret, frame = cap.read()
            if not ret:
                frame = None
                break
        cap.release()
        if frame is None:
            continue

        h, w = frame.shape[:2]
        target_w, target_h = preview_size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame_resized = cv2.resize(frame, (new_w, new_h))

        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        cameras.append((idx, frame_rgb))
    return cameras


def capture_best_faces(camera_index, max_frames, top_n, preview_placeholder=None):
    with SuppressStderr():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다. 장치를 확인해주세요.")

    frames = []
    scores = []

    progress_text = "📸 웹캠 촬영 중... 정면을 유지해주세요."
    bar = st.progress(0, text=progress_text)

    for i in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        if HAVE_MEDIAPIPE:
            with SuppressStderr():
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mp_face.process(rgb)

            if result.multi_face_landmarks:
                face = result.multi_face_landmarks[0]
                score = face_front_score(face.landmark, w, h)
            else:
                score = -1e9
        else:
            score = 0.0

        frames.append(frame.copy())
        scores.append(score)

        if preview_placeholder and (i % 3 == 0 or i == max_frames - 1):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            preview_placeholder.image(
                rgb_frame,
                caption="실시간 웹캠 프리뷰 (정면 유지)",
                width="stretch",
            )

        if i % 10 == 0 or i == max_frames - 1:
            percent = int((i / max_frames) * 100)
            bar.progress(percent, text=f"{progress_text} ({percent}%)")

    cap.release()
    cv2.destroyAllWindows()
    bar.empty()

    if not frames:
        raise RuntimeError("캡처된 프레임이 없습니다.")

    scores_np = np.array(scores)
    sorted_idx = scores_np.argsort()[::-1]
    top_idx = sorted_idx[: min(top_n, len(frames))]

    saved_paths = []
    top_scores = []
    for i, idx in enumerate(top_idx):
        out_path = os.path.join(CAPTURE_DIR, f"best_{i}.jpg")
        cv2.imwrite(out_path, frames[idx])
        saved_paths.append(out_path)
        top_scores.append(scores_np[idx])

    return saved_paths, top_scores
