import os
from xyz_sender import Client_PC

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import json
from core_logic import robot_json_to_image, generate_robot_drawing_gif, paper_to_robot, map_strokes_to_paper_mm, text_to_strokes_mm, lineart_to_strokes_json, STROKES_DIR
from gemini_api import generate_best_lineart, STYLE_PROMPTS
from camera_utils import probe_cameras, capture_best_faces

MAX_FRAMES_DEFAULT = 300
SAVE_TOP_N_DEFAULT = 3

st.set_page_config(page_title="AI Robot Portrait", layout="centered")

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    max-width: 900px;
}
.title-main {
    font-size: 2.6rem;
    font-weight: 800;
    text-align: center;
    padding-bottom: 0.5rem;
}
.subtitle {
    text-align: center;
    font-size: 1.05rem;
    color: #666;
    margin-bottom: 1.5rem;
}
.card {
    background: #fafafa;
    padding: 1.0rem 1.3rem;
    border-radius: 12px;
    border: 1px solid #e3e3e3;
    margin-top: 0.5rem;
    margin-bottom: 1.5rem;
    font-size: 0.95rem;
}
.result-card {
    background: #ffffff;
    padding: 1.5rem;
    border-radius: 12px;
    border: 2px solid #000000;
    margin-top: 2rem;
}
.stButton > button {
    width: 100%;
    background-color: #111827 !important;
    border-radius: 12px !important;
    height: 3.1rem;
    font-size: 1.05rem;
    font-weight: 600;
}
.candidate-caption {
    text-align: center;
    font-size: 0.9rem;
    color: #555;
    margin-top: 0.3rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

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



def main():
    st.markdown(
        '<div class="title-main">🤖 AI Robot Portrait Maker</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">버튼 한 번으로 촬영부터 로봇 경로 JSON 생성까지 '
        "자동으로 수행합니다.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="card">'
        "<b>1)</b> 사용할 카메라와 촬영/로봇 파라미터를 설정합니다.<br>"
        "<b>2)</b> 아래 버튼을 누르면, 카메라 응시 안내 후 자동으로 촬영-라인아트-벡터 변환-"
        "로봇 경로 JSON 생성까지 진행합니다.<br>"
        "<b>3)</b> 생성된 JSON 파일은 바로 다운로드해서 HCR5 컨트롤러에서 사용할 수 있습니다."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### 1️⃣ 사용할 카메라 선택")

    cameras = probe_cameras(max_devices=6, preview_size=(260, 180))
    if not cameras:
        st.error("사용 가능한 웹캠을 찾을 수 없습니다. 장치 연결을 확인해주세요.")
        st.stop()

    cols = st.columns(len(cameras))
    indices = []
    for i, (idx, preview) in enumerate(cameras):
        indices.append(idx)
        with cols[i]:
            st.image(preview, caption=f"Camera {idx}", width="stretch")

    selected_cam = st.radio(
        "위 미리보기 중에서 사용할 카메라를 선택하세요:",
        options=indices,
        format_func=lambda x: f"Camera {x}",
        horizontal=True,
    )

    with st.expander("⚙️ 촬영 / 종이 / 로봇 설정 열기", expanded=True):
        st.markdown("#### 📸 촬영 설정")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            max_frames = st.slider(
                "촬영 프레임 수",
                50,
                600,
                MAX_FRAMES_DEFAULT,
                step=50,
            )
        with col_c2:
            top_n = st.slider(
                "정면 후보 개수 (Top N)",
                1,
                5,
                SAVE_TOP_N_DEFAULT,
                step=1,
            )

        st.markdown("#### 📄 종이(A4 등) 설정 (mm)")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            paper_width_mm = st.number_input(
                "종이 가로 길이 (mm)",
                min_value=50.0,
                max_value=1000.0,
                value=297.0,
                step=1.0,
            )
        with col_p2:
            paper_height_mm = st.number_input(
                "종이 세로 길이 (mm)",
                min_value=50.0,
                max_value=1000.0,
                value=210.0,
                step=1.0,
            )
        with col_p3:
            margin_mm = st.number_input(
                "여백 (mm)",
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=1.0,
            )

        st.markdown("#### 🤖 로봇 좌표 설정 (HCR5 base 기준 mm)")
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            origin_x = st.number_input(
                "종이 원점 X (mm, 로봇 좌표계)",
                value=500.0,
                step=1.0,
            )
        with col_r2:
            origin_y = st.number_input(
                "종이 원점 Y (mm, 로봇 좌표계)",
                value=0.0,
                step=1.0,
            )
        with col_r3:
            origin_z = st.number_input(
                "종이 원점 Z (mm, 로봇 좌표계)",
                value=200.0,
                step=1.0,
            )

        col_r4, col_r5, col_r6 = st.columns(3)
        with col_r4:
            theta_deg = st.number_input(
                "종이 회전 각도 θ (deg)",
                help="로봇 XY 평면에서 CCW(+), 0도면 X축 방향과 평행",
                value=0.0,
                step=1.0,
            )
        with col_r5:
            z_draw = st.number_input(
                "그릴 때 Z (펜 down, mm)",
                value=198.0,
                step=0.5,
            )
        with col_r6:
            z_travel = st.number_input(
                "이동할 때 Z (펜 up, mm)",
                value=210.0,
                step=0.5,
            )

    st.write("")

    st.info("버튼을 누르면 **카메라를 응시해주세요** 안내 후, "
            "촬영 → 라인아트 생성 → 벡터화 → 종이(mm) 변환 → 로봇 경로 JSON 생성까지 자동으로 진행됩니다.")

    if st.button("🚀 지금 촬영하고 로봇 경로까지 생성하기", type="primary"):
        try:
            st.write("#### 📸 웹캠 촬영 중...")
            st.warning("카메라 렌즈를 바라봐 주세요.")
            live_preview = st.empty()
            best_paths, best_scores = capture_best_faces(
                selected_cam, max_frames, top_n, preview_placeholder=live_preview
            )
            live_preview.empty()
            st.session_state["BEST_PATHS"] = best_paths
            st.session_state["BEST_SCORES"] = best_scores
            st.success("촬영이 완료되었습니다. 아래에서 스타일을 선택한 후 라인아트 생성을 진행하세요.")
            st.session_state["SCROLL_DOWN"] = True
        except Exception as e:
            st.error(f"파이프라인 실행 중 오류 발생: {e}")
            st.stop()

    # 촬영 이후 단계: 후보 이미지, 스타일 선택, 라인아트/로봇 경로 생성
    best_paths = st.session_state.get("BEST_PATHS")
    if best_paths:
        best_scores = st.session_state.get("BEST_SCORES", [0.0] * len(best_paths))

        st.markdown("##### 🔍 정면 후보 이미지 (Top N)")
        cols = st.columns(len(best_paths))
        for i, (p, s) in enumerate(zip(best_paths, best_scores)):
            with cols[i]:
                st.image(p, width="stretch")
                st.markdown(
                    f'<div class="candidate-caption">best_{i} (score={s:.2f})</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("##### 🎨 원하는 스타일을 선택하세요")
        prev_style = st.session_state.get("STYLE_CHOICE", "일반")
        style_keys = list(STYLE_PROMPTS.keys())
        default_idx = style_keys.index(prev_style) if prev_style in style_keys else 0
        style_choice = st.radio(
            "라인아트 스타일",
            options=style_keys,
            index=default_idx,
            horizontal=True,
            key="style_radio",
        )
        st.session_state["STYLE_CHOICE"] = style_choice
        selected_style_prompt = STYLE_PROMPTS.get(style_choice, STYLE_PROMPTS["일반"])

        name_text = st.text_input(
            "종이 오른쪽 아래에 넣을 이름 (선택 사항)",
            value=st.session_state.get("NAME_TEXT", ""),
            max_chars=20,
            key="name_input",
        )
        st.session_state["NAME_TEXT"] = name_text

        if st.button("🎨 선택한 스타일로 라인아트 생성하기", key="btn_generate_lineart"):
            try:
                with st.spinner(f"🎨 {style_choice} 스타일로 라인아트 생성 중 (AI 모델 호출)..."):
                    final_line_path = generate_best_lineart(best_paths, selected_style_prompt)

                if final_line_path is None:
                    st.error("후보 이미지들에서 라인아트를 생성하지 못했습니다. 다시 시도해 주세요.")
                    st.stop()

                st.success("라인아트 생성 완료!")

                with st.spinner("✏️ 라인아트를 벡터(JSON)로 변환 중..."):
                    strokes_json_path, strokes_data = lineart_to_strokes_json(final_line_path)

                with st.spinner("📐 종이(mm) 좌표로 매핑 중..."):
                    strokes_mm = map_strokes_to_paper_mm(
                        strokes_data["strokes_norm"],
                        image_width=strokes_data["image_width"],
                        image_height=strokes_data["image_height"],
                        paper_width_mm=paper_width_mm,
                        paper_height_mm=paper_height_mm,
                        margin_mm=margin_mm,
                        flip_y=True,
                    )

                    # 이름 텍스트를 종이 오른쪽 아래에 strokes 로 추가
                    name_text = st.session_state.get("NAME_TEXT", "").strip()
                    if name_text:
                        name_strokes_mm = text_to_strokes_mm(
                            name_text,
                            paper_width_mm=paper_width_mm,
                            paper_height_mm=paper_height_mm,
                            margin_mm=margin_mm,
                        )
                        if name_strokes_mm:
                            strokes_mm.extend(name_strokes_mm)

                    base_name = os.path.splitext(os.path.basename(strokes_json_path))[0]

                    mm_json = {
                        "paper_width_mm": paper_width_mm,
                        "paper_height_mm": paper_height_mm,
                        "margin_mm": margin_mm,
                        "num_strokes": len(strokes_mm),
                        "strokes_mm": [
                            [[float(x), float(y)] for (x, y) in stroke]
                            for stroke in strokes_mm
                        ],
                    }

                    mm_json_path = os.path.join(
                        STROKES_DIR, f"{base_name}_mm.json"
                    )
                    with open(mm_json_path, "w", encoding="utf-8") as f:
                        json.dump(mm_json, f, ensure_ascii=False, indent=2)

                with st.spinner("🤖 로봇(HCR5) 좌표 경로 생성 중..."):
                    waypoints = paper_to_robot(
                        strokes_mm,
                        origin_x=origin_x,
                        origin_y=origin_y,
                        origin_z=origin_z,
                        theta_deg=theta_deg,
                        z_draw=z_draw,
                        z_travel=z_travel,
                    )

                    robot_json = {
                        "frame": "robot_base",
                        "paper": {
                            "width_mm": paper_width_mm,
                            "height_mm": paper_height_mm,
                            "margin_mm": margin_mm,
                        },
                        "origin": {
                            "x": float(origin_x),
                            "y": float(origin_y),
                            "z": float(origin_z),
                        },
                        "theta_deg": float(theta_deg),
                        "z_draw": float(z_draw),
                        "z_travel": float(z_travel),
                        "num_points": len(waypoints),
                        "waypoints": [w.model_dump() if hasattr(w, "model_dump") else w for w in waypoints],
                    }

                    data_dir = os.path.abspath(os.path.join('..', 'data'))

                    robot_json_path = os.path.join(
                        data_dir, f"coordinates.json"
                    )
                    print(robot_json_path)
                    with open(robot_json_path, "w", encoding="utf-8") as f:
                        json.dump(robot_json, f, ensure_ascii=False, indent=2)

                st.session_state["LAST_LINEART_PATH"] = final_line_path
                st.session_state["LAST_STROKES_JSON_PATH"] = strokes_json_path
                st.session_state["LAST_STROKES_DATA"] = strokes_data
                st.session_state["LAST_MM_JSON_PATH"] = mm_json_path
                st.session_state["LAST_MM_DATA"] = mm_json
                st.session_state["LAST_ROBOT_JSON_PATH"] = robot_json_path
                st.session_state["LAST_ROBOT_DATA"] = robot_json
                st.session_state["LAST_STYLE"] = style_choice

                st.success("✅ 전체 파이프라인 완료! 아래에서 결과를 확인하고 JSON을 다운로드하세요.")
                st.session_state["SCROLL_DOWN"] = True

            except Exception as e:
                st.error(f"파이프라인 실행 중 오류 발생: {e}")
                st.stop()

    st.markdown("### 4️⃣ 결과 확인 및 JSON 다운로드")

    last_lineart_preview = st.session_state.get("LAST_LINEART_PATH", None)
    if last_lineart_preview is not None:
        st.markdown("#### 🖼️ 현재 라인아트 미리보기") 
        if st.session_state.get("LAST_STYLE"):
            st.markdown(f"- 선택한 스타일: **{st.session_state['LAST_STYLE']}**")
        st.image(last_lineart_preview, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.get("LAST_ROBOT_DATA") is not None:
        if st.checkbox("벡터/로봇 JSON으로 재구축한 결과 보기 (이름 포함)", value=False):
            try:
                img = robot_json_to_image(
                    st.session_state["LAST_ROBOT_DATA"],
                    width=800,
                    height=800,
                    thickness=2,
                )
                st.image(img, caption="로봇 JSON 기반 재구축 결과", width="stretch")
            except Exception as e:
                st.error(f"재구축 중 오류: {e}")

    col_d1, col_d2, col_d3 = st.columns(3)

    if st.session_state.get("LAST_STROKES_JSON_PATH") is not None:
        with open(
            st.session_state["LAST_STROKES_JSON_PATH"], "r", encoding="utf-8"
        ) as f:
            strokes_raw = f.read()
        with col_d1:
            st.download_button(
                "✏️ strokes JSON 다운로드",
                data=strokes_raw,
                file_name=os.path.basename(
                    st.session_state["LAST_STROKES_JSON_PATH"]
                ),
                mime="application/json",
                key="dl_strokes_json",
            )

    if st.session_state.get("LAST_MM_DATA") is not None:
        mm_bytes = json.dumps(
            st.session_state["LAST_MM_DATA"], ensure_ascii=False, indent=2
        ).encode("utf-8")
        default_name = os.path.basename(
            st.session_state.get("LAST_MM_JSON_PATH", "strokes_mm.json")
        )
        with col_d2:
            mm_name = st.text_input(
                "mm JSON 파일 이름", value=default_name, key="mm_filename"
            )
            final_name = (
                mm_name if mm_name.endswith(".json") else mm_name + ".json"
            )
            st.download_button(
                "📐 mm JSON 다운로드",
                data=mm_bytes,
                file_name=final_name,
                mime="application/json",
                key="dl_mm_json",
            )

    if st.session_state.get("LAST_ROBOT_DATA") is not None:
        robot_bytes = json.dumps(
            st.session_state["LAST_ROBOT_DATA"], ensure_ascii=False, indent=2
        ).encode("utf-8")
        default_robot_name = os.path.basename(
            st.session_state.get("LAST_ROBOT_JSON_PATH", "robot_path.json")
        )
        with col_d3:
            robot_name = st.text_input(
                "로봇 JSON 파일 이름", value=default_robot_name, key="robot_filename"
            )
            robot_final_name = (
                robot_name if robot_name.endswith(".json") else robot_name + ".json"
            )
            st.download_button(
                "🤖 로봇 JSON 다운로드",
                data=robot_bytes,
                file_name=robot_final_name,
                mime="application/json",
                key="dl_robot_json",
            )
 
        if st.button("## 로봇으로 그림 그리기", type = "primary"):
            try:
                client = Client_PC()  # 서버 연결 객체 생성

                # 1. 서버 연결 가능한지 테스트
                try:
                    _ = client.get_status()
                except Exception as conn_error:
                    raise Exception("서버에 연결할 수 없습니다. 서버가 켜져 있는지 확인하세요.") from conn_error

                # 2. JSON 파일이 유효한지 확인
                uploaded_json_file = st.session_state.get("LAST_ROBOT_JSON_PATH")
                if not uploaded_json_file or not os.path.exists(uploaded_json_file):
                    raise Exception(f"JSON 파일을 찾을 수 없습니다: {uploaded_json_file}")

                # 3. 서버 포인트 초기화
                client.clear_points()

                # 4. JSON 파일 업로드
                num_added_points = client.upload_points_from_json(uploaded_json_file)

                st.success(f"서버에 {num_added_points}개의 포인트 전송 완료!")

            except Exception as e:
                st.error(f"오류 발생: {e}")

        st.markdown("---")
    st.markdown("### 6️⃣ 로봇 JSON 시뮬레이션 (경로 검증용)")

    st.write("로봇 경로 JSON을 업로드하거나, 방금 생성된 로봇 JSON을 시뮬레이션할 수 있습니다.")

    last_robot_data = st.session_state.get("LAST_ROBOT_DATA", None)
    if last_robot_data is not None:
        st.markdown("#### 🔁 현재 세션의 로봇 경로 시뮬레이션")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("🖼️ 정지 이미지로 확인 (현재 로봇 JSON)", key="sim_robot_static_current"):
                try:
                    img = robot_json_to_image(last_robot_data, width=800, height=800, thickness=2)
                    st.image(img, caption="현재 로봇 JSON 경로 재구축", width="stretch")
                except Exception as e:
                    st.error(f"로봇 경로 재구성 오류: {e}")

        with col_r2:
            if st.button("🎥 그리기 순서 GIF (현재 로봇 JSON)", key="sim_robot_gif_current"):
                try:
                    gif_path = os.path.join(STROKES_DIR, "robot_drawing_preview.gif")
                    with st.spinner("로봇 경로 GIF 생성 중..."):
                        generate_robot_drawing_gif(
                            last_robot_data,
                            gif_path,
                            width=800,
                            height=800,
                            thickness=2,
                            fps=20,
                            step_per_frame=5,
                        )
                    st.success("로봇 경로 GIF 생성 완료!")
                    st.image(gif_path, caption="로봇 드로잉 순서 미리보기", width="stretch")
                except Exception as e:
                    st.error(f"로봇 GIF 생성 오류: {e}")

    st.markdown("#### 📂 로봇 JSON 파일 업로드로 시뮬레이션")
    uploaded_robot = st.file_uploader(
        "robot JSON 파일을 업로드하세요 (예: *_robot.json)",
        type=["json"],
        key="uploaded_robot_json",
    )

    if uploaded_robot is not None:
        try:
            robot_data = json.load(uploaded_robot)

            col_u1, col_u2 = st.columns(2)
            with col_u1:
                if st.button("🖼️ 정지 이미지로 확인 (업로드)", key="sim_robot_static_uploaded"):
                    try:
                        img = robot_json_to_image(robot_data, width=800, height=800, thickness=2)
                        st.image(img, caption="업로드된 로봇 JSON 경로 재구축", width="stretch")
                    except Exception as e:
                        st.error(f"재구성 오류: {e}")

            with col_u2:
                if st.button("🎥 그리기 순서 GIF (업로드)", key="sim_robot_gif_uploaded"):
                    try:
                        gif_path = os.path.join(STROKES_DIR, "uploaded_robot_drawing_preview.gif")
                        with st.spinner("로봇 경로 GIF 생성 중..."):
                            generate_robot_drawing_gif(
                                robot_data,
                                gif_path,
                                width=800,
                                height=800,
                                thickness=2,
                                fps=20,
                                step_per_frame=5,
                            )
                        st.success("로봇 경로 GIF 생성 완료!")
                        st.image(
                            gif_path,
                            caption="업로드된 로봇 JSON 드로잉 순서 미리보기",
                            width="stretch"
                        )
                    except Exception as e:
                        st.error(f"GIF 생성 오류: {e}")

        except Exception as e:
            st.error(f"업로드 로봇 JSON 처리 중 오류: {e}")

    # 작업 후 자동으로 페이지 맨 아래로 스크롤
    if st.session_state.get("SCROLL_DOWN", False):
        components.html(
            """
            <script>
            // Streamlit main section 기준으로 스크롤 이동
            const mainSection = window.parent.document.querySelector('section.main');
            if (mainSection) {
              mainSection.scrollTo({top: mainSection.scrollHeight, behavior: 'smooth'});
            } else {
              window.parent.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'});
            }
            </script>
            """,
            height=0,
        )
        st.session_state["SCROLL_DOWN"] = False


if __name__ == "__main__":
    main()
