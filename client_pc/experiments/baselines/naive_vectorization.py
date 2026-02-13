"""Naive vectorization baseline (without greedy sorting)."""

import json
import os

import cv2
import numpy as np
from skimage.morphology import skeletonize


def lineart_to_strokes_naive(image_path: str,
                             min_contour_length: float = 8.0,
                             output_json_path: str = None) -> dict:
    """
    Naive vectorization: skeletonization + raw contour extraction.

    논문: "naive contour-following baseline" - processes contours in the
    raw order of extraction without greedy nearest-neighbor optimization.

    Args:
        image_path: 라인아트 이미지 경로
        min_contour_length: 최소 contour 길이
        output_json_path: 출력 JSON 경로 (None이면 저장 안 함)

    Returns:
        strokes_data dict (core_logic의 lineart_to_strokes_json과 동일 형식)

    알고리즘:
        1. 이미지 로드 및 전처리
        2. Skeletonization (morphological)
        3. Contour extraction
        4. ❌ Greedy sorting 제거 (raw order 유지)
        5. Normalized strokes 계산

    Note:
        core_logic.lineart_to_strokes_json의 sort_strokes_greedy() 호출만 제거한 버전
    """
    # 1. 이미지 로드
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # 2. 그레이스케일 변환
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # bbox 추출 (선이 있는 영역만)
    bbox = _extract_lineart_bbox(gray_full)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        gray = gray_full[y1:y2 + 1, x1:x2 + 1]
    else:
        gray = gray_full.copy()
        print("Warning: lineart empty, using full image")

    h, w = gray.shape[:2]

    # 3. 이진화 (Otsu)
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 4. Morphological closing (작은 간격 채우기)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed_binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 5. Skeletonization
    binary_bool = closed_binary > 0
    skeleton = skeletonize(binary_bool)
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    # 6. Contour extraction
    contours, _ = cv2.findContours(
        skeleton_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    # 7. Strokes 추출 (sampling으로 포인트 수 줄이기)
    strokes_px = []
    for cnt in contours:
        length = cv2.arcLength(cnt, False)
        if length < min_contour_length:
            continue

        # Contour의 포인트를 샘플링
        cnt_pts = cnt.reshape(-1, 2)  # (N, 2)
        n_pts = len(cnt_pts)

        # N이 클수록 샘플링 간격 증가
        if n_pts > 800:
            step = 4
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

    # 8. ❌ Greedy sorting 제거 - raw order 유지
    # strokes_px = sort_strokes_greedy(strokes_px)  # <- 이 줄이 제거됨!

    # 9. Normalized strokes 계산
    strokes_norm = [
        [[x / w, y / h] for (x, y) in stroke]
        for stroke in strokes_px
    ]

    # 10. 결과 데이터 구성
    data = {
        "image_width": w,
        "image_height": h,
        "num_strokes": len(strokes_px),
        "strokes_px": strokes_px,
        "strokes_norm": strokes_norm,
    }

    # 11. JSON 저장 (옵션)
    if output_json_path is not None:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✓ Saved naive strokes to: {output_json_path}")

    return data


def _extract_lineart_bbox(gray: np.ndarray):
    """
    그레이 이미지에서 선이 있는 영역의 bounding box를 찾는다.
    거의 흰색(>=250)은 배경으로 보고 제외한다.

    Returns:
        (x1, y1, x2, y2) or None
    """
    ys, xs = np.where(gray < 250)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return x1, y1, x2, y2


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python naive_vectorization.py <lineart_image>")
        sys.exit(1)

    lineart_path = sys.argv[1]

    # Naive vectorization
    output_json = lineart_path.replace(".png", "_naive_strokes.json")
    strokes_data = lineart_to_strokes_naive(lineart_path, output_json_path=output_json)

    print(f"\nNaive Vectorization Result:")
    print(f"  Image size: {strokes_data['image_width']}x{strokes_data['image_height']}")
    print(f"  Number of strokes: {strokes_data['num_strokes']}")
    print(f"  Output: {output_json}")
