"""
테스트용 샘플 데이터셋 생성 스크립트

실제 얼굴 이미지가 없을 때 간단한 synthetic 이미지를 생성하여
실험 코드를 테스트할 수 있습니다.
"""

import argparse
import os

import cv2
import numpy as np


def create_synthetic_face(width=256, height=256, seed=None):
    """
    간단한 synthetic 얼굴 이미지 생성 (테스트용).

    Args:
        width: 이미지 가로 크기
        height: 이미지 세로 크기
        seed: 랜덤 시드

    Returns:
        생성된 이미지 (BGR)
    """
    if seed is not None:
        np.random.seed(seed)

    # 빈 캔버스 (피부색)
    skin_color = (200 + np.random.randint(-20, 20),
                 180 + np.random.randint(-20, 20),
                 160 + np.random.randint(-20, 20))
    img = np.full((height, width, 3), skin_color, dtype=np.uint8)

    # 얼굴 윤곽 (타원)
    center = (width // 2, height // 2)
    axes = (width // 3, int(height // 2.2))
    cv2.ellipse(img, center, axes, 0, 0, 360, skin_color, -1)

    # 눈 (2개)
    eye_y = height // 3
    eye_spacing = width // 4

    # 왼쪽 눈
    left_eye_center = (center[0] - eye_spacing, eye_y)
    cv2.circle(img, left_eye_center, 15, (255, 255, 255), -1)  # 흰자
    cv2.circle(img, left_eye_center, 8, (100, 80, 60), -1)    # 눈동자

    # 오른쪽 눈
    right_eye_center = (center[0] + eye_spacing, eye_y)
    cv2.circle(img, right_eye_center, 15, (255, 255, 255), -1)
    cv2.circle(img, right_eye_center, 8, (100, 80, 60), -1)

    # 코 (간단한 선)
    nose_top = (center[0], int(height * 0.45))
    nose_bottom = (center[0], int(height * 0.6))
    cv2.line(img, nose_top, nose_bottom, (150, 130, 110), 2)

    # 입 (호)
    mouth_center = (center[0], int(height * 0.75))
    mouth_axes = (width // 6, height // 12)
    cv2.ellipse(img, mouth_center, mouth_axes, 0, 0, 180, (180, 100, 100), 3)

    # 눈썹 (2개)
    eyebrow_y_offset = 25
    eyebrow_length = 30

    # 왼쪽 눈썹
    left_eyebrow_start = (left_eye_center[0] - eyebrow_length // 2,
                         left_eye_center[1] - eyebrow_y_offset)
    left_eyebrow_end = (left_eye_center[0] + eyebrow_length // 2,
                       left_eye_center[1] - eyebrow_y_offset)
    cv2.line(img, left_eyebrow_start, left_eyebrow_end, (80, 60, 40), 3)

    # 오른쪽 눈썹
    right_eyebrow_start = (right_eye_center[0] - eyebrow_length // 2,
                          right_eye_center[1] - eyebrow_y_offset)
    right_eyebrow_end = (right_eye_center[0] + eyebrow_length // 2,
                        right_eye_center[1] - eyebrow_y_offset)
    cv2.line(img, right_eyebrow_start, right_eyebrow_end, (80, 60, 40), 3)

    # 약간의 노이즈 추가 (현실성)
    noise = np.random.randint(-10, 10, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def create_test_dataset(output_dir: str, num_images: int = 50):
    """
    테스트용 synthetic 얼굴 데이터셋 생성.

    Args:
        output_dir: 출력 디렉토리
        num_images: 생성할 이미지 개수
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Creating {num_images} synthetic face images in {output_dir}...")

    for i in range(num_images):
        # 다양한 크기의 이미지 생성
        sizes = [256, 320, 384, 512]
        size = sizes[i % len(sizes)]

        img = create_synthetic_face(width=size, height=size, seed=i * 42)

        # 저장
        output_path = os.path.join(output_dir, f"synthetic_face_{i:03d}.jpg")
        cv2.imwrite(output_path, img)

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{num_images} images...")

    print(f"✓ Created {num_images} synthetic face images!")
    print(f"  Saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Create synthetic test dataset for experiments"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./dataset/test_synthetic",
        help="Output directory (default: ./dataset/test_synthetic)"
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=50,
        help="Number of images to generate (default: 50)"
    )

    args = parser.parse_args()

    create_test_dataset(args.output, args.num_images)

    print("\nYou can now run experiments with this test dataset:")
    print(f"  python -m experiments.run_all_experiments --dataset {args.output} --no-gemini")


if __name__ == "__main__":
    main()
