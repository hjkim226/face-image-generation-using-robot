"""로직 모듈: 이미지/벡터 처리 및 좌표 변환 유틸리티."""

import json
import math
import os
import sys
import warnings
from typing import List, Tuple

import cv2
import imageio
import numpy as np
from skimage.morphology import skeletonize

# 노이즈를 줄이고 서드파티 라이브러리의 경고를 숨긴다.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")


class SuppressStderr:
    """일부 라이브러리 초기화 시 stderr 노이즈를 숨기기 위한 컨텍스트 매니저."""

    def __enter__(self):
        self.old_stderr = os.dup(sys.stderr.fileno())
        self.devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.devnull, sys.stderr.fileno())

    def __exit__(self, exc_type, exc_value, traceback):
        os.dup2(self.old_stderr, sys.stderr.fileno())
        os.close(self.devnull)
        os.close(self.old_stderr)


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CAPTURE_DIR = os.path.join(BASE_DIR, "captured")
LINEART_DIR = os.path.join(BASE_DIR, "lineart")
STROKES_DIR = os.path.join(BASE_DIR, "strokes")

os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(LINEART_DIR, exist_ok=True)
os.makedirs(STROKES_DIR, exist_ok=True)


def robot_json_to_image(
    robot_data: dict,
    width: int = 800,
    height: int = 800,
    thickness: int = 2,
) -> np.ndarray:
    """
    로봇 JSON을 2D 캔버스에 시뮬레이션하여 BGR 이미지로 반환한다.
    paper/origin/theta 정보를 활용해 실제 위치에 맞게 그린다.
    """
    waypoints = robot_data.get("waypoints", [])
    if not waypoints:
        raise ValueError("waypoints 가 비어 있습니다.")

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    paper_info = robot_data.get("paper")
    origin = robot_data.get("origin")
    theta_deg = float(robot_data.get("theta_deg", 0.0))

    use_paper = paper_info is not None and origin is not None

    if use_paper:
        paper_w_mm = float(paper_info["width_mm"])
        paper_h_mm = float(paper_info["height_mm"])

        scale_paper = 0.9 * min(width / paper_w_mm, height / paper_h_mm)
        paper_w_px = paper_w_mm * scale_paper
        paper_h_px = paper_h_mm * scale_paper

        paper_left = int((width - paper_w_px) / 2.0)
        paper_top = int((height - paper_h_px) / 2.0)
        paper_right = int(paper_left + paper_w_px)
        paper_bottom = int(paper_top + paper_h_px)

        cv2.rectangle(
            canvas,
            (paper_left, paper_top),
            (paper_right, paper_bottom),
            (230, 230, 230),
            thickness=-1,
        )
        cv2.rectangle(
            canvas,
            (paper_left, paper_top),
            (paper_right, paper_bottom),
            (0, 0, 0),
            thickness=2,
        )

        ox = float(origin["x"])
        oy = float(origin["y"])

        theta = math.radians(theta_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        def robot_to_paper_xy(xr, yr):
            dx = xr - ox
            dy = yr - oy
            xp = cos_t * dx + sin_t * dy
            yp = -sin_t * dx + cos_t * dy
            return xp, yp

        def paper_to_pixel(xp, yp):
            px = int(paper_left + xp * scale_paper)
            py = int(paper_top + (paper_h_mm - yp) * scale_paper)
            return px, py

        prev_px, prev_py, prev_pen = None, None, 0

        for wp in waypoints:
            if int(wp.get("pen", 0)) not in (0, 1):
                continue

            xr = float(wp["x"])
            yr = float(wp["y"])
            pen = int(wp.get("pen", 0))

            xp, yp = robot_to_paper_xy(xr, yr)
            px, py = paper_to_pixel(xp, yp)

            if pen == 1 and prev_pen == 1 and prev_px is not None:
                cv2.line(
                    canvas,
                    (prev_px, prev_py),
                    (px, py),
                    (0, 0, 0),
                    thickness,
                    lineType=cv2.LINE_AA,
                )

            prev_px, prev_py, prev_pen = px, py, pen

        return canvas

    xs = [wp["x"] for wp in waypoints if wp.get("pen", 0) == 1]
    ys = [wp["y"] for wp in waypoints if wp.get("pen", 0) == 1]
    if not xs or not ys:
        raise ValueError("pen=1 인 구간이 없습니다. 그릴 내용이 없어요.")

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x == 0:
        span_x = 1e-6
    if span_y == 0:
        span_y = 1e-6

    scale = 0.9 * min(width / span_x, height / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    offset_x = (width - draw_w) / 2.0
    offset_y = (height - draw_h) / 2.0

    def map_point(x, y):
        px = int(offset_x + (x - min_x) * scale)
        py = int(offset_y + (max_y - y) * scale)
        return px, py

    prev_px, prev_py, prev_pen = None, None, 0
    for wp in waypoints:
        x = float(wp["x"])
        y = float(wp["y"])
        pen = int(wp.get("pen", 0))
        px, py = map_point(x, y)

        if pen == 1 and prev_pen == 1 and prev_px is not None:
            cv2.line(
                canvas,
                (prev_px, prev_py),
                (px, py),
                (0, 0, 0),
                thickness,
                lineType=cv2.LINE_AA,
            )

        prev_px, prev_py, prev_pen = px, py, pen

    return canvas


def generate_robot_drawing_gif(
    robot_data: dict,
    save_path: str,
    width: int = 800,
    height: int = 800,
    thickness: int = 2,
    fps: int = 15,
    step_per_frame: int = 5,
):
    """
    robot_json 의 waypoints를 따라가는 드로잉 과정을 GIF로 생성.
    - paper/origin/theta 가 있으면 종이 박스 안에서 실제 위치에 맞게 그림.
    - step_per_frame: 몇 개 segment마다 한 프레임씩 저장할지 (프레임 수 제어용)
    """
    waypoints = robot_data.get("waypoints", [])
    if not waypoints:
        raise ValueError("waypoints 가 비어 있습니다.")

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    frames = []

    paper_info = robot_data.get("paper")
    origin = robot_data.get("origin")
    theta_deg = float(robot_data.get("theta_deg", 0.0))

    use_paper = paper_info is not None and origin is not None

    if use_paper:
        paper_w_mm = float(paper_info["width_mm"])
        paper_h_mm = float(paper_info["height_mm"])

        scale_paper = 0.9 * min(width / paper_w_mm, height / paper_h_mm)
        paper_w_px = paper_w_mm * scale_paper
        paper_h_px = paper_h_mm * scale_paper

        paper_left = int((width - paper_w_px) / 2.0)
        paper_top = int((height - paper_h_px) / 2.0)
        paper_right = int(paper_left + paper_w_px)
        paper_bottom = int(paper_top + paper_h_px)

        def draw_paper_box(img):
            cv2.rectangle(
                img,
                (paper_left, paper_top),
                (paper_right, paper_bottom),
                (230, 230, 230),
                thickness=-1,
            )
            cv2.rectangle(
                img,
                (paper_left, paper_top),
                (paper_right, paper_bottom),
                (0, 0, 0),
                thickness=2,
            )

        draw_paper_box(canvas)

        ox = float(origin["x"])
        oy = float(origin["y"])
        theta = math.radians(theta_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        def robot_to_paper_xy(xr, yr):
            dx = xr - ox
            dy = yr - oy
            xp = cos_t * dx + sin_t * dy
            yp = -sin_t * dx + cos_t * dy
            return xp, yp

        def paper_to_pixel(xp, yp):
            px = int(paper_left + xp * scale_paper)
            py = int(paper_top + (paper_h_mm - yp) * scale_paper)
            return px, py

        frames.append(canvas.copy())

        prev_px, prev_py, prev_pen = None, None, 0
        segment_count = 0

        for wp in waypoints:
            pen = int(wp.get("pen", 0))
            if pen not in (0, 1):
                continue

            xr = float(wp["x"])
            yr = float(wp["y"])
            xp, yp = robot_to_paper_xy(xr, yr)
            px, py = paper_to_pixel(xp, yp)

            if pen == 1 and prev_pen == 1 and prev_px is not None:
                cv2.line(
                    canvas,
                    (prev_px, prev_py),
                    (px, py),
                    (0, 0, 0),
                    thickness,
                    lineType=cv2.LINE_AA,
                )
                segment_count += 1
                if segment_count % step_per_frame == 0:
                    frames.append(canvas.copy())

            prev_px, prev_py, prev_pen = px, py, pen

        for _ in range(fps * 2):
            frames.append(canvas.copy())

        imageio.mimsave(save_path, frames, fps=fps, loop=0)
        return save_path

    xs = [wp["x"] for wp in waypoints if wp.get("pen", 0) == 1]
    ys = [wp["y"] for wp in waypoints if wp.get("pen", 0) == 1]
    if not xs or not ys:
        raise ValueError("pen=1 인 구간이 없습니다. 그릴 내용이 없어요.")

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x == 0:
        span_x = 1e-6
    if span_y == 0:
        span_y = 1e-6

    scale = 0.9 * min(width / span_x, height / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    offset_x = (width - draw_w) / 2.0
    offset_y = (height - draw_h) / 2.0

    def map_point(x, y):
        px = int(offset_x + (x - min_x) * scale)
        py = int(offset_y + (max_y - y) * scale)
        return px, py

    frames.append(canvas.copy())

    prev_px, prev_py, prev_pen = None, None, 0
    segment_count = 0

    for wp in waypoints:
        x = float(wp["x"])
        y = float(wp["y"])
        pen = int(wp.get("pen", 0))
        px, py = map_point(x, y)

        if pen == 1 and prev_pen == 1 and prev_px is not None:
            cv2.line(
                canvas,
                (prev_px, prev_py),
                (px, py),
                (0, 0, 0),
                thickness,
                lineType=cv2.LINE_AA,
            )
            segment_count += 1
            if segment_count % step_per_frame == 0:
                frames.append(canvas.copy())

        prev_px, prev_py, prev_pen = px, py, pen

    for _ in range(fps * 2):
        frames.append(canvas.copy())

    imageio.mimsave(save_path, frames, fps=fps, loop=0)
    return save_path


def paper_to_robot(
    strokes_mm,
    origin_x: float,
    origin_y: float,
    origin_z: float,
    theta_deg: float,
    z_draw: float,
    z_travel: float,
):
    """
    strokes_mm: [[[x_mm, y_mm], ...], ...]   # 종이 좌표 (mm), (0,0) = 종이 왼쪽 아래
    origin_*:   로봇 기준에서 종이 왼쪽 아래(0,0)가 있는 위치 (mm)
    theta_deg:  종이가 로봇 XY 평면에서 얼마나 회전했는지 (도 단위, CCW)
    z_draw:     펜이 종이에 닿는 Z 높이 (mm)
    z_travel:   펜을 들고 이동할 Z 높이 (mm)

    반환: 로봇에 보내기 좋은 waypoints 리스트
           [
             {"x": ..., "y": ..., "z": ..., "pen": 0 or 1},
             ...
           ]
    pen=0: 펜 up, pen=1: 펜 down (그리기)
    """
    theta = math.radians(theta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    waypoints = []

    for stroke in strokes_mm:
        if not stroke:
            continue

        sx, sy = stroke[0]
        rx = origin_x + cos_t * sx - sin_t * sy
        ry = origin_y + sin_t * sx + cos_t * sy

        waypoints.append({
            "x": float(rx),
            "y": float(ry),
            "z": float(z_travel),
            "pen": 0,
        })

        for (x_mm, y_mm) in stroke:
            rx = origin_x + cos_t * x_mm - sin_t * y_mm
            ry = origin_y + sin_t * x_mm + cos_t * y_mm

            waypoints.append({
                "x": float(rx),
                "y": float(ry),
                "z": float(z_draw),
                "pen": 1,
            })

        ex, ey = stroke[-1]
        rx = origin_x + cos_t * ex - sin_t * ey
        ry = origin_y + sin_t * ex + cos_t * ey
        waypoints.append({
            "x": float(rx),
            "y": float(ry),
            "z": float(z_travel),
            "pen": 0,
        })

    return waypoints


def compute_main_bbox_from_norm(strokes_norm):
    """
    strokes_norm: [[[u,v], ...], ...]  (u,v ∈ [0,1])
    - 시그니처(오른쪽 아래 작은 덩어리)를 heuristic 으로 제외하고
      '메인 오브젝트(얼굴/몸)'의 bbox(u_min, v_min, u_max, v_max)를 구한다.
    """

    def is_signature_stroke(stroke):
        us = [p[0] for p in stroke]
        vs = [p[1] for p in stroke]
        min_u, max_u = min(us), max(us)
        min_v, max_v = min(vs), max(vs)

        width_u = max_u - min_u
        height_v = max_v - min_v

        if max_u > 0.7 and max_v > 0.7 and width_u < 0.3 and height_v < 0.3:
            return True
        return False

    u_min, v_min = 1.0, 1.0
    u_max, v_max = 0.0, 0.0

    any_main = False
    for stroke in strokes_norm:
        if is_signature_stroke(stroke):
            continue

        any_main = True
        for (u, v) in stroke:
            if u < u_min:
                u_min = u
            if u > u_max:
                u_max = u
            if v < v_min:
                v_min = v
            if v > v_max:
                v_max = v

    if (not any_main) or (u_max <= u_min) or (v_max <= v_min):
        u_min, v_min, u_max, v_max = 0.0, 0.0, 1.0, 1.0

    return u_min, v_min, u_max, v_max


def map_strokes_to_paper_mm(
    strokes_norm: List[List[List[float]]],
    image_width: float,
    image_height: float,
    paper_width_mm: float,
    paper_height_mm: float,
    margin_mm: float = 10.0,
    flip_y: bool = True,
) -> List[List[Tuple[float, float]]]:
    """
    노멀라이즈된 strokes를 종이(mm) 좌표로 매핑한다.
    이미지 비율을 유지하며 종이 안에 최대 크기로 배치한다.
    strokes_norm: [[[u, v], ...], ...], u,v in [0,1]
      - u = x_px / image_width
      - v = y_px / image_height
    image_width, image_height: 라인아트 원본 이미지 해상도 (px)

    반환: [[[x_mm, y_mm], ...], ...]
    - 원본 이미지의 가로/세로 비율(image_width:image_height)을 보존하면서
      종이(mm) 안에 '메인 오브젝트(얼굴/몸)'를 최대한 크게 배치.
    - 6DOF 시그니처(오른쪽 아래 작은 텍스트)는 위치는 유지하되,
      bbox 계산에서는 제외해서 사람 중심으로 센터링.
    """

    draw_w = paper_width_mm - 2 * margin_mm
    draw_h = paper_height_mm - 2 * margin_mm
    if draw_w <= 0 or draw_h <= 0:
        raise ValueError("여백이 너무 커서 그릴 영역이 없습니다.")

    u_min, v_min, u_max, v_max = compute_main_bbox_from_norm(strokes_norm)

    main_width_px = (u_max - u_min) * image_width
    main_height_px = (v_max - v_min) * image_height
    if main_width_px <= 0:
        main_width_px = 1e-6
    if main_height_px <= 0:
        main_height_px = 1e-6

    scale_factor = min(draw_w / main_width_px, draw_h / main_height_px)

    scaled_w = main_width_px * scale_factor
    scaled_h = main_height_px * scale_factor

    offset_x = (paper_width_mm - scaled_w) / 2.0
    offset_y = (paper_height_mm - scaled_h) / 2.0

    strokes_mm: List[List[Tuple[float, float]]] = []

    for stroke in strokes_norm:
        mm_stroke = []
        for (u, v) in stroke:
            x_px = (u - u_min) * image_width
            y_px = (v - v_min) * image_height

            x_mm = offset_x + x_px * scale_factor
            if flip_y:
                y_mm = offset_y + (main_height_px - y_px) * scale_factor
            else:
                y_mm = offset_y + y_px * scale_factor

            mm_stroke.append((x_mm, y_mm))
        strokes_mm.append(mm_stroke)

    return strokes_mm


def text_to_strokes_mm(
    text: str,
    paper_width_mm: float,
    paper_height_mm: float,
    margin_mm: float = 10.0,
    target_height_mm: float = 10.0,
) -> List[List[Tuple[float, float]]]:
    """
    입력 텍스트를 종이(mm) 좌표의 단순 선(strokes) 리스트로 변환한다.
    스켈레톤 추출 후 오른쪽 아래에 배치한다.
    입력된 문자열을 종이(mm) 좌표계 상의 단순 선(strokes)로 변환한다.
    - OpenCV 글자 렌더링 + skeletonize 를 이용해 문자 윤곽선을 추출
    - 추출된 픽셀 좌표를 종이(mm) 영역의 오른쪽 아래 구역에 매핑
    - 반환 형식: [[[x_mm, y_mm], ...], ...]
    """
    text = text.strip()
    if not text:
        return []

    # 임시 흑백 캔버스 (텍스트 전용)
    H, W = 100, 400
    img = np.full((H, W), 255, dtype=np.uint8)

    # Use a TrueType font that supports Korean.
    # Look for Korean fonts inside the local fonts/ directory first
    from PIL import ImageFont, ImageDraw, Image
    # base_dir = directory of this file (client_pc)
    base_dir = os.path.abspath(os.path.dirname(__file__))
    fonts_dir = os.path.join(base_dir, "fonts")
    parent_fonts_dir = os.path.join(os.path.dirname(base_dir), "fonts")

    candidate_paths = []
    # 1) Prefer fonts in client_pc/fonts
    if os.path.isdir(fonts_dir):
        for fname in os.listdir(fonts_dir):
            lower = fname.lower()
            if lower.endswith(".ttf") or lower.endswith(".ttc") or lower.endswith(".otf"):
                candidate_paths.append(os.path.join(fonts_dir, fname))
    # 2) Then check project_root/fonts if present
    if os.path.isdir(parent_fonts_dir):
        for fname in os.listdir(parent_fonts_dir):
            lower = fname.lower()
            if lower.endswith(".ttf") or lower.endswith(".ttc") or lower.endswith(".otf"):
                candidate_paths.append(os.path.join(parent_fonts_dir, fname))

    # Fallback system font paths
    candidate_paths.extend([
        "/Library/Fonts/AppleGothic.ttf",
        "/System/Library/Fonts/Apple SD Gothic Neo.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ])
    font_path = None
    for p in candidate_paths:
        if p and os.path.exists(p):
            font_path = p
            break

    if font_path is None:
        print("[text_to_strokes_mm] Korean font not found in local fonts/ or system. Name will be skipped.")
        return []

    try:
        font = ImageFont.truetype(font_path, 48)
    except Exception as e:
        print(f"[text_to_strokes_mm] Failed to load font '{font_path}': {e}. Name will be skipped.")
        return []

    # Measure text size using PIL
    pil_img_tmp = Image.fromarray(img)
    draw_tmp = ImageDraw.Draw(pil_img_tmp)
    # Use textbbox if available, fall back to font metrics
    try:
        bbox = draw_tmp.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        try:
            # Older Pillow versions
            text_w, text_h = font.getsize(text)
        except Exception:
            return []
    if text_w == 0 or text_h == 0:
        return []

    # 캔버스 안에 들어가도록 스케일 계산
    scale = min((W - 20) / float(text_w), (H - 20) / float(text_h))
    # Resize font accordingly (we already know font_path is valid here)
    font_size_scaled = max(1, int(48 * scale))
    try:
        font = ImageFont.truetype(font_path, font_size_scaled)
    except Exception as e:
        print(f"[text_to_strokes_mm] Failed to resize font '{font_path}': {e}. Name will be skipped.")
        return []
    pil_img_tmp = Image.fromarray(img)
    draw_tmp = ImageDraw.Draw(pil_img_tmp)
    # Recompute text size with updated font
    try:
        bbox = draw_tmp.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        try:
            text_w, text_h = font.getsize(text)
        except Exception:
            text_w, text_h = 0, 0
    if text_w == 0 or text_h == 0:
        return []
    text_size = (text_w, text_h)
    org_x = (W - text_size[0]) // 2
    org_y = (H + text_size[1]) // 2

    # Draw Korean text using PIL
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    draw.text((org_x, org_y - text_h), text, font=font, fill=0)
    img = np.array(pil_img)

    # 스켈레톤 추출
    _, binary = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    binary_bool = binary > 0
    skeleton = skeletonize(binary_bool)
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    contours, _ = cv2.findContours(
        skeleton_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    strokes_px = []
    xs_all = []
    ys_all = []
    min_contour_length = 5.0
    approx_ratio = 0.002

    for cnt in contours:
        length = cv2.arcLength(cnt, False)
        if length < min_contour_length:
            continue

        eps = length * approx_ratio
        approx = cv2.approxPolyDP(cnt, eps, False)

        pts = [(int(p[0][0]), int(p[0][1])) for p in approx]
        if len(pts) >= 2:
            strokes_px.append(pts)
            for x, y in pts:
                xs_all.append(x)
                ys_all.append(y)

    if not strokes_px or not xs_all or not ys_all:
        return []

    x_min, x_max = min(xs_all), max(xs_all)
    y_min, y_max = min(ys_all), max(ys_all)
    width_px = max(1, x_max - x_min)
    height_px = max(1, y_max - y_min)

    # 종이 높이의 일부로 텍스트 높이를 제한
    max_text_height = paper_height_mm * 0.12
    name_height_mm = min(target_height_mm, max_text_height)
    if name_height_mm <= 0:
        name_height_mm = 5.0

    scale_mm_per_px = name_height_mm / float(height_px)
    text_width_mm = width_px * scale_mm_per_px

    # 종이 오른쪽 아래에 배치
    x_start_mm = max(margin_mm, paper_width_mm - margin_mm - text_width_mm)
    y_start_mm = margin_mm + name_height_mm

    strokes_mm: List[List[Tuple[float, float]]] = []
    for stroke in strokes_px:
        mm_stroke = []
        for (x_px, y_px) in stroke:
            rel_x = (x_px - x_min)
            rel_y = (y_px - y_min)
            x_mm = x_start_mm + rel_x * scale_mm_per_px
            # y 축은 아래에서 위로 증가하도록 뒤집기
            y_mm = y_start_mm + (height_px - rel_y) * scale_mm_per_px
            mm_stroke.append((float(x_mm), float(y_mm)))
        strokes_mm.append(mm_stroke)

    return strokes_mm


def save_strokes_mm_json(
    strokes_data: dict,
    paper_width_mm: float,
    paper_height_mm: float,
    margin_mm: float = 10.0,
):
    """
    기존 strokes JSON(data)을 받아서 종이(mm) 좌표로 변환한 새 JSON을 저장한다.
    """
    strokes_norm = strokes_data["strokes_norm"]
    img_w = float(strokes_data["image_width"])
    img_h = float(strokes_data["image_height"])

    strokes_mm = map_strokes_to_paper_mm(
        strokes_norm,
        image_width=img_w,
        image_height=img_h,
        paper_width_mm=paper_width_mm,
        paper_height_mm=paper_height_mm,
        margin_mm=margin_mm,
        flip_y=True,
    )

    base = os.path.splitext(
        os.path.basename(strokes_data.get("source_image", "strokes"))
    )[0]

    out = {
        "paper_width_mm": paper_width_mm,
        "paper_height_mm": paper_height_mm,
        "margin_mm": margin_mm,
        "num_strokes": len(strokes_mm),
        "strokes_mm": [
            [[float(x), float(y)] for (x, y) in stroke]
            for stroke in strokes_mm
        ],
    }

    out_path = os.path.join(STROKES_DIR, f"{base}_mm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return out_path, out


def sort_strokes_greedy(strokes_px):
    if not strokes_px:
        return []

    unvisited = strokes_px[:]
    ordered = [unvisited.pop(0)]
    current_pos = ordered[0][-1]

    while unvisited:
        best_idx = -1
        best_dist = float("inf")
        reverse_stroke = False

        for i, stroke in enumerate(unvisited):
            start_pt = stroke[0]
            end_pt = stroke[-1]

            dist_start = math.hypot(
                current_pos[0] - start_pt[0], current_pos[1] - start_pt[1]
            )

            dist_end = math.hypot(
                current_pos[0] - end_pt[0], current_pos[1] - end_pt[1]
            )

            if dist_start < best_dist:
                best_dist = dist_start
                best_idx = i
                reverse_stroke = False

            if dist_end < best_dist:
                best_dist = dist_end
                best_idx = i
                reverse_stroke = True

        next_stroke = unvisited.pop(best_idx)

        if reverse_stroke:
            next_stroke = next_stroke[::-1]

        ordered.append(next_stroke)
        current_pos = next_stroke[-1]

    return ordered


def generate_drawing_gif(strokes_data: dict, save_path: str, fps: int = 15):
    w = int(strokes_data["image_width"])
    h = int(strokes_data["image_height"])
    strokes = strokes_data["strokes_px"]

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    frames = []
    frames.append(canvas.copy())

    for stroke in strokes:
        if len(stroke) < 2:
            continue

        pts = np.array(stroke, np.int32)
        pts = pts.reshape((-1, 1, 2))

        cv2.polylines(
            canvas,
            [pts],
            isClosed=False,
            color=(0, 0, 0),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        frames.append(canvas.copy())

    for _ in range(fps * 2):
        frames.append(canvas.copy())

    imageio.mimsave(save_path, frames, fps=fps, loop=0)

    return save_path


def extract_lineart_bbox(gray: np.ndarray):
    """
    그레이 이미지에서 선이 있는 영역의 bounding box를 찾는다. 
    거의 흰색(>=250)은 배경으로 보고 제외한다.
    반환: (x1, y1, x2, y2) / x2, y2 는 포함되는 마지막 인덱스.
    """
    ys, xs = np.where(gray < 250)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return x1, y1, x2, y2


def lineart_to_strokes_json(
    image_path: str,
    min_contour_length: float = 8.0,
):
    """
    라인아트 이미지를 스켈레톤 기반 벡터(strokes) JSON으로 변환한다.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"이미지를 읽을 수 없습니다: {image_path}")

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bbox = extract_lineart_bbox(gray_full)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        gray = gray_full[y1:y2 + 1, x1:x2 + 1]
    else:
        gray = gray_full.copy()
        print("Warning: lineart empty, using full image")

    h, w = gray.shape[:2]

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed_binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    binary_bool = closed_binary > 0
    skeleton = skeletonize(binary_bool)
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    contours, _ = cv2.findContours(
        skeleton_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    strokes_px = []
    for cnt in contours:
        length = cv2.arcLength(cnt, False)
        if length < min_contour_length:
            continue

        # contour 의 포인트를 그대로 쓰되, 포인트 수에 따라 일정 간격으로 샘플링해서 개수를 줄인다
        cnt_pts = cnt.reshape(-1, 2)  # (N, 2)
        n_pts = len(cnt_pts)

        # N이 클수록 샘플링은 하되, 이전보다 디테일을 조금 더 살리기 위해 간격을 완화
        if n_pts > 800:
            step = 4     # 아주 긴 컨투어만 4 포인트마다 샘플링
        elif n_pts > 400:
            step = 3
        elif n_pts > 160:
            step = 2
        else:
            step = 1

        sampled = cnt_pts[::step]

        # 시작/끝 포인트는 최대한 유지
        if len(sampled) >= 2:
            sampled[0] = cnt_pts[0]
            sampled[-1] = cnt_pts[-1]
        else:
            sampled = cnt_pts

        pts = [[int(p[0]), int(p[1])] for p in sampled]
        if len(pts) >= 2:
            strokes_px.append(pts)

    strokes_px = sort_strokes_greedy(strokes_px)

    strokes_norm = [
        [[x / w, y / h] for (x, y) in stroke]
        for stroke in strokes_px
    ]

    data = {
        "image_width": w,
        "image_height": h,
        "num_strokes": len(strokes_px),
        "strokes_px": strokes_px,
        "strokes_norm": strokes_norm,
    }

    base = os.path.splitext(os.path.basename(image_path))[0]
    json_path = os.path.join(STROKES_DIR, f"{base}_strokes.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json_path, data


def strokes_json_to_image(strokes_data: dict, thickness: int = 1) -> np.ndarray:
    w = int(strokes_data["image_width"])
    h = int(strokes_data["image_height"])
    strokes = strokes_data["strokes_px"]

    canvas = np.full((h, w), 255, dtype=np.uint8)

    for stroke in strokes:
        if len(stroke) < 2:
            continue
        for i in range(len(stroke) - 1):
            x1, y1 = stroke[i]
            x2, y2 = stroke[i + 1]
            cv2.line(canvas, (x1, y1), (x2, y2), 0, thickness)

    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    return canvas_bgr
