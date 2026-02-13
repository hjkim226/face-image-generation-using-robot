"""DexiNed (Dense Extreme Inception Network for Edge Detection) baseline."""

import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np


# DexiNed 모델 경로 설정
DEXINED_REPO_URL = "https://github.com/xavysp/DexiNed.git"
DEXINED_WEIGHTS_URL = "https://github.com/xavysp/DexiNed/releases/download/v1.0/10_model.pth"


def download_file(url: str, output_path: str):
    """파일 다운로드 with progress bar."""
    print(f"Downloading {url}...")

    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f"\r  Progress: {percent}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, output_path, reporthook=progress_hook)
    print("\n  Download completed!")


def setup_dexined(base_dir: str = None):
    """
    DexiNed 모델 설정 및 다운로드.

    Args:
        base_dir: DexiNed를 설치할 기본 디렉토리

    Returns:
        (dexined_repo_path, weights_path)
    """
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")

    base_dir = os.path.abspath(base_dir)
    os.makedirs(base_dir, exist_ok=True)

    dexined_repo_path = os.path.join(base_dir, "DexiNed")
    weights_path = os.path.join(base_dir, "dexined_weights", "10_model.pth")

    # 1. DexiNed repository clone (없으면)
    if not os.path.exists(dexined_repo_path):
        print("Setting up DexiNed repository...")
        import subprocess
        try:
            subprocess.run(
                ["git", "clone", DEXINED_REPO_URL, dexined_repo_path],
                check=True,
                capture_output=True
            )
            print(f"✓ DexiNed repository cloned to: {dexined_repo_path}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to clone DexiNed repository: {e}")
            print("  Please manually clone from:", DEXINED_REPO_URL)
            return None, None

    # 2. 사전학습 가중치 다운로드 (없으면)
    if not os.path.exists(weights_path):
        print("Downloading DexiNed pretrained weights...")
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        try:
            download_file(DEXINED_WEIGHTS_URL, weights_path)
            print(f"✓ Weights saved to: {weights_path}")
        except Exception as e:
            print(f"✗ Failed to download weights: {e}")
            print("  Please manually download from:", DEXINED_WEIGHTS_URL)
            return dexined_repo_path, None

    return dexined_repo_path, weights_path


def generate_lineart_dexined(input_path: str,
                             output_path: str = None,
                             use_gpu: bool = False) -> str:
    """
    DexiNed 모델로 라인아트 생성.

    논문: "DexiNed (Deep Learning-based Dense Extreme Inception Network)"

    Args:
        input_path: 입력 이미지 경로
        output_path: 출력 이미지 경로 (None이면 자동 생성)
        use_gpu: GPU 사용 여부

    Returns:
        생성된 라인아트 이미지 경로

    Note:
        - PyTorch 및 DexiNed 의존성 필요
        - 첫 실행 시 자동으로 repository clone 및 weights 다운로드
    """
    # DexiNed 설정 및 다운로드
    repo_path, weights_path = setup_dexined()

    if repo_path is None or weights_path is None:
        print("✗ DexiNed setup failed. Using fallback to Canny edge detection.")
        # Fallback: Canny edge detection
        from .canny_edge import generate_lineart_canny
        return generate_lineart_canny(input_path, output_path)

    # DexiNed 모듈 import
    sys.path.insert(0, repo_path)

    try:
        import torch
        from model import DexiNed
    except ImportError as e:
        print(f"✗ Failed to import DexiNed or PyTorch: {e}")
        print("  Please install: pip install torch torchvision")
        print("  Using fallback to Canny edge detection.")
        from .canny_edge import generate_lineart_canny
        return generate_lineart_canny(input_path, output_path)

    # 디바이스 설정
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 모델 로드
    model = DexiNed().to(device)

    if os.path.exists(weights_path):
        print(f"Loading weights from: {weights_path}")
        checkpoint = torch.load(weights_path, map_location=device)
        model.load_state_dict(checkpoint)
    else:
        print("Warning: Pretrained weights not found. Using random initialization.")

    model.eval()

    # 입력 이미지 로드 및 전처리
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    # 리사이즈 (DexiNed는 특정 크기로 학습됨)
    # 일반적으로 512x512 또는 원본 크기 유지
    # 여기서는 원본 크기 유지하되, 32의 배수로 패딩
    new_h = ((h - 1) // 32 + 1) * 32
    new_w = ((w - 1) // 32 + 1) * 32

    img_resized = cv2.resize(img_rgb, (new_w, new_h))

    # 정규화
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0).to(device)

    # 추론
    with torch.no_grad():
        outputs = model(img_tensor)

    # 출력 처리 (DexiNed는 여러 scale의 출력을 반환)
    # 마지막 출력 사용
    if isinstance(outputs, (list, tuple)):
        edge_map = outputs[-1]
    else:
        edge_map = outputs

    # Tensor -> NumPy
    edge_map = edge_map.squeeze().cpu().numpy()

    # 0-255 범위로 스케일링
    edge_map = (edge_map * 255).astype(np.uint8)

    # 원본 크기로 리사이즈
    edge_map = cv2.resize(edge_map, (w, h))

    # 이진화
    _, binary = cv2.threshold(edge_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Non-Maximum Suppression (edge thinning)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thinned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # 흰 배경에 검은 선
    lineart = cv2.bitwise_not(thinned)

    # 출력 경로 생성
    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(base_dir, f"{base_name}_dexined.png")

    # 저장
    cv2.imwrite(output_path, lineart)

    return output_path


def generate_lineart_dexined_simple(input_path: str, output_path: str = None) -> str:
    """
    Simplified DexiNed baseline (dependencies가 없을 때 fallback).

    DexiNed 설치가 복잡하므로, 간단한 대안으로 HED (Holistically-Nested Edge Detection)
    또는 Canny를 사용.

    Args:
        input_path: 입력 이미지 경로
        output_path: 출력 이미지 경로

    Returns:
        생성된 라인아트 이미지 경로
    """
    print("Using simplified edge detection (Canny with fine-tuning)...")

    # 입력 이미지 로드
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Bilateral filter (edge-preserving smoothing)
    smoothed = cv2.bilateralFilter(gray, 9, 75, 75)

    # Multi-scale edge detection
    edges1 = cv2.Canny(smoothed, 30, 100)
    edges2 = cv2.Canny(smoothed, 50, 150)
    edges3 = cv2.Canny(smoothed, 70, 200)

    # Combine edges
    edges_combined = cv2.bitwise_or(edges1, cv2.bitwise_or(edges2, edges3))

    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges_cleaned = cv2.morphologyEx(edges_combined, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 흰 배경에 검은 선
    lineart = cv2.bitwise_not(edges_cleaned)

    # 출력 경로 생성
    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(base_dir, f"{base_name}_dexined_simple.png")

    # 저장
    cv2.imwrite(output_path, lineart)

    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python dexined_edge.py <input_image>")
        sys.exit(1)

    input_path = sys.argv[1]

    # DexiNed (full version)
    try:
        print("Attempting to use DexiNed model...")
        output1 = generate_lineart_dexined(input_path, use_gpu=False)
        print(f"✓ Saved: {output1}")
    except Exception as e:
        print(f"DexiNed failed: {e}")
        print("Falling back to simplified version...")

        # Simplified version
        output2 = generate_lineart_dexined_simple(input_path)
        print(f"✓ Saved: {output2}")
