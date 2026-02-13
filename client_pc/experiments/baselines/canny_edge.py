"""Canny Edge Detection + Otsu Thresholding baseline."""

import os

import cv2
import numpy as np


def generate_lineart_canny(input_path: str,
                           output_path: str = None,
                           blur_kernel_size: int = 5,
                           canny_threshold1: int = 30,
                           canny_threshold2: int = 90) -> str:
    """
    Canny Edge Detection + Otsu thresholding으로 라인아트 생성.

    논문: "Canny Edge Detection (traditional gradient-based method)"

    Args:
        input_path: 입력 이미지 경로
        output_path: 출력 이미지 경로 (None이면 자동 생성)
        blur_kernel_size: Gaussian blur 커널 크기 (홀수)
        canny_threshold1: Canny edge detection 하한 임계값
        canny_threshold2: Canny edge detection 상한 임계값

    Returns:
        생성된 라인아트 이미지 경로

    알고리즘:
        1. 입력 이미지 로드 및 그레이스케일 변환
        2. Gaussian blur로 노이즈 제거
        3. Canny edge detection
        4. Otsu thresholding으로 이진화
        5. Morphological operations으로 후처리
    """
    # 입력 이미지 로드
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")

    # 그레이스케일 변환
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 1. Gaussian blur로 노이즈 제거
    if blur_kernel_size > 0:
        # 커널 크기는 홀수여야 함
        if blur_kernel_size % 2 == 0:
            blur_kernel_size += 1
        blurred = cv2.GaussianBlur(gray, (blur_kernel_size, blur_kernel_size), 0)
    else:
        blurred = gray.copy()

    # 2. Canny edge detection
    edges = cv2.Canny(blurred, canny_threshold1, canny_threshold2)

    # 3. Otsu thresholding으로 이진화 (이미 edges는 0/255이지만, 재이진화로 품질 향상)
    _, binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges = cv2.dilate(edges, kernel, iterations=1)
    # 4. 흰 배경에 검은 선으로 반전 (라인아트 스타일)
    lineart = cv2.bitwise_not(edges)

    # 출력 경로 생성
    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(base_dir, f"{base_name}_canny.png")

    # 저장
    cv2.imwrite(output_path, lineart)

    return output_path


def generate_lineart_canny_adaptive(input_path: str,
                                    output_path: str = None) -> str:
    """
    Adaptive Canny edge detection (자동 임계값 설정).

    Args:
        input_path: 입력 이미지 경로
        output_path: 출력 이미지 경로

    Returns:
        생성된 라인아트 이미지 경로

    알고리즘:
        - 중간값(median)을 기반으로 Canny threshold 자동 계산
        - lower = max(0, (1 - sigma) * median)
        - upper = min(255, (1 + sigma) * median)
    """
    # 입력 이미지 로드
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")

    # 그레이스케일 변환
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold 계산
    median = np.median(blurred)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))

    # Canny edge detection
    edges = cv2.Canny(blurred, lower, upper)

    # 후처리
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 흰 배경에 검은 선
    lineart = cv2.bitwise_not(closed)

    # 출력 경로 생성
    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(base_dir, f"{base_name}_canny_adaptive.png")

    # 저장
    cv2.imwrite(output_path, lineart)

    return output_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python canny_edge.py <input_image>")
        sys.exit(1)

    input_path = sys.argv[1]

    # 일반 Canny
    print("Generating lineart with Canny edge detection...")
    output1 = generate_lineart_canny(input_path)
    print(f"✓ Saved: {output1}")

    # Adaptive Canny
    print("Generating lineart with adaptive Canny...")
    output2 = generate_lineart_canny_adaptive(input_path)
    print(f"✓ Saved: {output2}")
