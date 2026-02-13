"""Evaluation metrics for lineart generation and vectorization experiments."""

import math
from typing import List, Tuple

import cv2
import numpy as np


# ============================================================================
# A 실험: Lineart Generation Quality Metrics
# ============================================================================

def calculate_line_continuity(strokes_px: List[List[Tuple[int, int]]],
                              long_stroke_threshold: int = 30) -> float:
    """
    Line Continuity: stroke 길이 가중 평균 품질 점수.

    각 stroke의 길이와 매끄러움을 기반으로 가중 평균을 계산.
    긴 stroke가 많고 매끄러울수록 높은 점수.

    Args:
        strokes_px: 픽셀 단위 stroke 리스트
        long_stroke_threshold: 긴 stroke로 간주할 최소 길이 (px)

    Returns:
        Line continuity percentage (0-100)

    알고리즘:
        1. 각 stroke의 길이와 smoothness 계산
        2. quality = smoothness / 100 (0-1)
        3. 긴 stroke (>threshold)의 길이×quality 합 / 전체 stroke 길이 합
        4. 비율을 0-100으로 스케일
    """
    if not strokes_px:
        return 0.0

    total_length_all = 0.0       # 모든 stroke의 총 길이
    weighted_quality_sum = 0.0   # 긴 stroke의 (길이 × quality) 합

    # 디버깅: 처음 5개 stroke만 출력
    debug_count = 0
    max_debug = 5

    for stroke in strokes_px:
        if len(stroke) < 2:
            continue

        # stroke 길이 계산
        stroke_length = 0.0
        for i in range(len(stroke) - 1):
            x1, y1 = stroke[i]
            x2, y2 = stroke[i + 1]
            stroke_length += math.hypot(x2 - x1, y2 - y1)

        total_length_all += stroke_length

        # smoothness 계산
        angle_changes = []
        if len(stroke) >= 3:
            for i in range(len(stroke) - 2):
                p1 = np.array(stroke[i])
                p2 = np.array(stroke[i + 1])
                p3 = np.array(stroke[i + 2])

                v1 = p2 - p1
                v2 = p3 - p2

                len1 = np.linalg.norm(v1)
                len2 = np.linalg.norm(v2)

                if len1 < 1e-6 or len2 < 1e-6:
                    continue

                cos_angle = np.dot(v1, v2) / (len1 * len2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                angle_changes.append(angle)

        if angle_changes:
            mean_angle = np.mean(angle_changes)
            smoothness = max(0.0, 100.0 * (1.0 - mean_angle / np.pi))
        else:
            smoothness = 50.0

        quality = smoothness / 100.0  # 0-1 스케일

        # 긴 stroke만 quality에 기여
        if stroke_length > long_stroke_threshold:
            weighted_quality_sum += stroke_length * quality
        # 짧은 stroke는 total_length_all에만 포함 (분모에 기여 → 패널티)

        # 디버깅
        is_long = stroke_length > long_stroke_threshold
        if debug_count < max_debug:
            print(f"      [Stroke {debug_count+1}] len={stroke_length:.1f}px, smooth={smoothness:.1f}, quality={quality:.2f}, long={'Y' if is_long else 'N'}")
            debug_count += 1

    if total_length_all < 1e-6:
        return 0.0

    continuity = (weighted_quality_sum / total_length_all) * 100.0

    # 전체 요약 출력
    print(f"      → weighted_quality={weighted_quality_sum:.1f}, total_length={total_length_all:.1f}, continuity={continuity:.1f}%")

    return continuity


def calculate_line_smoothness(strokes_px: List[List[Tuple[int, int]]]) -> float:
    """
    Line Smoothness: 선의 매끄러움 정도 (각도 변화량 기반).

    낮은 점수 = 지저분하고 꼬불꼬불한 선
    높은 점수 = 매끄럽고 깔끔한 선

    Args:
        strokes_px: 픽셀 단위 stroke 리스트

    Returns:
        Smoothness score (0-100, 높을수록 매끄러움)

    알고리즘:
        1. 각 stroke에서 연속된 3개 점으로 각도 변화 계산
        2. 급격한 각도 변화가 많으면 점수 감점
        3. 평균 각도 변화를 0-100 스케일로 변환
    """
    if not strokes_px:
        return 0.0

    total_angle_changes = []

    for stroke in strokes_px:
        if len(stroke) < 3:
            continue

        for i in range(len(stroke) - 2):
            p1 = np.array(stroke[i])
            p2 = np.array(stroke[i + 1])
            p3 = np.array(stroke[i + 2])

            # 두 벡터 계산
            v1 = p2 - p1
            v2 = p3 - p2

            # 벡터 길이
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)

            if len1 < 1e-6 or len2 < 1e-6:
                continue

            # 각도 계산 (라디안)
            cos_angle = np.dot(v1, v2) / (len1 * len2)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle)

            # 각도 변화 (0 ~ π)
            total_angle_changes.append(angle)

    if not total_angle_changes:
        return 50.0  # 중간 점수

    # 평균 각도 변화 (라디안)
    mean_angle_change = np.mean(total_angle_changes)

    # 0-100 스케일로 변환 (각도가 작을수록 매끄러움)
    # π (180도) -> 0점, 0도 -> 100점
    smoothness = max(0.0, 100.0 * (1.0 - mean_angle_change / np.pi))

    return smoothness


def calculate_stroke_straightness(strokes_px: List[List[Tuple[int, int]]]) -> float:
    """
    Stroke Straightness Ratio: 실제 길이 / 직선 거리 비율.

    1.0에 가까울수록 직선, 높을수록 꼬불꼬불함.

    Args:
        strokes_px: 픽셀 단위 stroke 리스트

    Returns:
        Average straightness ratio (평균적으로 1.0에 가까울수록 좋음)

    알고리즘:
        1. 각 stroke의 실제 길이 계산
        2. 시작점-끝점 직선 거리 계산
        3. ratio = 실제 길이 / 직선 거리
        4. 평균 ratio 반환 (1.0이 이상적, 높을수록 구불구불)
    """
    if not strokes_px:
        return 1.0

    ratios = []

    for stroke in strokes_px:
        if len(stroke) < 2:
            continue

        # 실제 길이 계산
        actual_length = 0.0
        for i in range(len(stroke) - 1):
            x1, y1 = stroke[i]
            x2, y2 = stroke[i + 1]
            actual_length += math.hypot(x2 - x1, y2 - y1)

        # 직선 거리 계산
        start = np.array(stroke[0])
        end = np.array(stroke[-1])
        straight_distance = np.linalg.norm(end - start)

        if straight_distance < 1e-6:
            continue

        ratio = actual_length / straight_distance
        ratios.append(ratio)

    if not ratios:
        return 1.0

    return np.mean(ratios)


def calculate_noise_ratio(skeleton_img: np.ndarray,
                          min_component_size: int = 20) -> float:
    """
    Noise Ratio: isolated artifact pixels / structural edge pixels.

    논문 정의: "ratio of isolated artifact pixels to structural edge pixels"

    Args:
        skeleton_img: skeletonized 이미지 (0 or 255, uint8)
        min_component_size: noise로 판단할 최소 component 크기 (px, 기본값 20으로 증가)

    Returns:
        Noise ratio percentage (0-100)

    알고리즘:
        1. Connected component analysis 수행
        2. 크기가 min_component_size보다 작은 component를 noise로 분류
        3. noise pixels / total edge pixels 계산
    """
    if skeleton_img is None or skeleton_img.size == 0:
        return 0.0

    # 이진화 (0 or 1)
    binary = (skeleton_img > 0).astype(np.uint8)

    # Connected components 분석
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    total_edge_pixels = np.sum(binary)
    if total_edge_pixels == 0:
        return 0.0

    # 각 component의 크기 확인 (배경 제외)
    noise_pixels = 0
    for label in range(1, num_labels):  # 0은 배경
        component_size = stats[label, cv2.CC_STAT_AREA]

        # 작은 component는 noise로 판단
        if component_size < min_component_size:
            noise_pixels += component_size

    noise_ratio = (noise_pixels / total_edge_pixels) * 100.0
    return noise_ratio


def calculate_semantic_coherence(continuity: float, noise_ratio: float) -> str:
    """
    Semantic Coherence: Low/Medium/High.

    논문 정의: "qualitative assessment of facial feature preservation"
    이미 계산된 continuity와 noise_ratio를 기반으로 종합 품질 점수를 산출.

    Args:
        continuity: line continuity 값 (0-100)
        noise_ratio: noise ratio 값 (0-100)

    Returns:
        "Low", "Medium", or "High"

    알고리즘:
        continuity와 noise_ratio를 결합한 quality score 기반 분류.
        quality = continuity - noise_ratio * 3.0
        - High: quality >= 83 (높은 continuity, 낮은 noise)
        - Medium: quality >= 76
        - Low: quality < 76
    """
    quality = continuity - noise_ratio * 3.0

    if quality >= 83:
        return "High"
    elif quality >= 76:
        return "Medium"
    else:
        return "Low"


# ============================================================================
# B 실험: Vectorization and Drawing Performance Metrics
# ============================================================================

def calculate_pen_travel_distance(strokes_mm: List[List[Tuple[float, float]]]) -> float:
    """
    Pen Travel Distance: 각 stroke 간 이동 거리 합계 (펜 up 상태).

    논문 정의: "non-drawing movement in air"

    Args:
        strokes_mm: mm 단위 stroke 리스트 [[[x_mm, y_mm], ...], ...]

    Returns:
        Total pen travel distance in mm

    알고리즘:
        1. stroke[i]의 끝점과 stroke[i+1]의 시작점 간 거리 계산
        2. 모든 거리 합산
    """
    if not strokes_mm or len(strokes_mm) <= 1:
        return 0.0

    total_travel = 0.0

    for i in range(len(strokes_mm) - 1):
        if not strokes_mm[i] or not strokes_mm[i + 1]:
            continue

        # 현재 stroke의 끝점
        end_x, end_y = strokes_mm[i][-1]

        # 다음 stroke의 시작점
        start_x, start_y = strokes_mm[i + 1][0]

        # 거리 계산
        distance = math.hypot(start_x - end_x, start_y - end_y)
        total_travel += distance

    return total_travel


def calculate_total_drawing_time(strokes_mm: List[List[Tuple[float, float]]],
                                 pen_speed: float = 50.0,      # mm/s
                                 travel_speed: float = 100.0) -> float:  # mm/s
    """
    Total Drawing Time: 전체 그리기 시간 (분).

    Args:
        strokes_mm: mm 단위 stroke 리스트
        pen_speed: 그리기 속도 (mm/s, pen down)
        travel_speed: 이동 속도 (mm/s, pen up)

    Returns:
        Total time in minutes

    알고리즘:
        1. Drawing time: 각 stroke 길이 합 / pen_speed
        2. Travel time: pen_travel_distance / travel_speed
        3. Total = drawing_time + travel_time
    """
    if not strokes_mm:
        return 0.0

    # 1. Drawing time 계산 (각 stroke 내부 그리기)
    total_drawing_distance = 0.0
    for stroke in strokes_mm:
        if len(stroke) < 2:
            continue

        for i in range(len(stroke) - 1):
            x1, y1 = stroke[i]
            x2, y2 = stroke[i + 1]
            distance = math.hypot(x2 - x1, y2 - y1)
            total_drawing_distance += distance

    drawing_time = total_drawing_distance / pen_speed if pen_speed > 0 else 0.0

    # 2. Travel time 계산 (stroke 간 이동)
    pen_travel = calculate_pen_travel_distance(strokes_mm)
    travel_time = pen_travel / travel_speed if travel_speed > 0 else 0.0

    # 3. Total time (초 단위 -> 분 단위)
    total_time_seconds = drawing_time + travel_time
    total_time_minutes = total_time_seconds / 60.0

    return total_time_minutes


def calculate_drawing_distance(strokes_mm: List[List[Tuple[float, float]]]) -> float:
    """
    Total drawing distance: 실제 그리기 거리 합계 (펜 down 상태).

    Args:
        strokes_mm: mm 단위 stroke 리스트

    Returns:
        Total drawing distance in mm
    """
    if not strokes_mm:
        return 0.0

    total_distance = 0.0

    for stroke in strokes_mm:
        if len(stroke) < 2:
            continue

        for i in range(len(stroke) - 1):
            x1, y1 = stroke[i]
            x2, y2 = stroke[i + 1]
            distance = math.hypot(x2 - x1, y2 - y1)
            total_distance += distance

    return total_distance


# ============================================================================
# Utility Functions
# ============================================================================

def extract_strokes_from_lineart(lineart_path: str,
                                min_contour_length: float = 15.0) -> List[List[Tuple[int, int]]]:
    """
    라인아트 이미지에서 stroke 추출 (메트릭 계산용).

    Args:
        lineart_path: 라인아트 이미지 경로
        min_contour_length: 최소 contour 길이 (기본값 15.0으로 증가)

    Returns:
        픽셀 단위 stroke 리스트
    """
    img = cv2.imread(lineart_path)
    if img is None:
        return []

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Skeletonize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    from skimage.morphology import skeletonize
    binary_bool = binary > 0
    skeleton = skeletonize(binary_bool)
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    # Contour extraction
    contours, _ = cv2.findContours(skeleton_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    strokes_px = []
    for cnt in contours:
        length = cv2.arcLength(cnt, False)
        if length < min_contour_length:
            continue

        pts = [[int(p[0][0]), int(p[0][1])] for p in cnt]
        if len(pts) >= 2:
            strokes_px.append(pts)

    return strokes_px


if __name__ == "__main__":
    # 테스트
    print("Testing metrics.py...")

    # 테스트 데이터 생성
    test_strokes_px = [
        [(0, 0), (10, 0), (20, 0), (30, 0)],  # 길이 30px
        [(5, 5), (6, 6)],  # 길이 ~1.4px (짧음)
        [(50, 50), (60, 60), (70, 70)],  # 길이 ~28px
    ]

    # Line Continuity 테스트
    continuity = calculate_line_continuity(test_strokes_px, threshold_px=10)
    print(f"Line Continuity: {continuity:.1f}% (expected: ~66.7%)")

    # Noise Ratio 테스트
    test_skeleton = np.zeros((100, 100), dtype=np.uint8)
    # 큰 component
    cv2.line(test_skeleton, (10, 10), (90, 90), 255, 1)
    # 작은 noise components
    test_skeleton[5, 5] = 255
    test_skeleton[95, 95] = 255

    noise = calculate_noise_ratio(test_skeleton, min_component_size=5)
    print(f"Noise Ratio: {noise:.1f}%")

    # Pen Travel Distance 테스트
    test_strokes_mm = [
        [(0.0, 0.0), (10.0, 0.0)],
        [(20.0, 0.0), (30.0, 0.0)],  # travel = 10mm
    ]
    travel = calculate_pen_travel_distance(test_strokes_mm)
    print(f"Pen Travel Distance: {travel:.1f}mm (expected: 10.0mm)")

    # Drawing Time 테스트
    drawing_time = calculate_total_drawing_time(test_strokes_mm, pen_speed=50.0, travel_speed=100.0)
    print(f"Drawing Time: {drawing_time:.4f}min")

    print("✓ metrics.py test completed!")
