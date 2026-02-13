"""
Experiment A: Lineart Generation Quality Comparison

논문 재현: Table I - Comparison of line art vectorization methods
- Canny + Otsu
- DexiNed
- Proposed (Gemini 2.5)

평가 메트릭:
- Line Continuity (%)
- Noise Ratio (%)
- Semantic Coherence (Low/Medium/High)
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.baselines.canny_edge import generate_lineart_canny
from experiments.baselines.dexined_edge import generate_lineart_dexined_simple
from experiments.metrics import (
    calculate_line_continuity,
    calculate_line_smoothness,
    calculate_stroke_straightness,
    calculate_noise_ratio,
    calculate_semantic_coherence,
    extract_strokes_from_lineart,
)
from experiments.utils import (
    create_comparison_plots,
    download_celeba_dataset,
    load_dataset,
    print_table_I,
    save_results_to_csv,
)
from gemini_api import generate_best_lineart, STYLE_PROMPTS


def run_lineart_comparison(
    dataset_dir: str,
    output_dir: str,
    num_images: int = 50,
    use_gemini: bool = True,
    gemini_style: str = "일반",
):
    """
    A 실험 실행: 3가지 방법으로 라인아트 생성 후 메트릭 비교.

    Args:
        dataset_dir: 입력 이미지 디렉토리
        output_dir: 결과 저장 디렉토리
        num_images: 사용할 이미지 개수
        use_gemini: Gemini API 사용 여부 (False면 skip)
        gemini_style: Gemini 스타일 ("일반", "지브리", "웹툰", "팝아트")

    Returns:
        결과 DataFrame
    """
    print("\n" + "="*80)
    print("EXPERIMENT A: LINEART GENERATION QUALITY COMPARISON")
    print("="*80 + "\n")

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    lineart_dir = os.path.join(output_dir, "lineart")
    os.makedirs(lineart_dir, exist_ok=True)

    # 하위 디렉토리
    canny_dir = os.path.join(lineart_dir, "canny")
    dexined_dir = os.path.join(lineart_dir, "dexined")
    gemini_dir = os.path.join(lineart_dir, "gemini")
    os.makedirs(canny_dir, exist_ok=True)
    os.makedirs(dexined_dir, exist_ok=True)
    os.makedirs(gemini_dir, exist_ok=True)

    # 데이터셋 로드
    print(f"Loading dataset from: {dataset_dir}")
    image_paths = load_dataset(dataset_dir, max_images=num_images)

    if len(image_paths) == 0:
        print(f"\n✗ No images found in {dataset_dir}")
        print("  Please prepare dataset first.")
        return None

    print(f"✓ Found {len(image_paths)} images")

    if len(image_paths) < num_images:
        print(f"  Warning: Only {len(image_paths)} images available (requested {num_images})")
        num_images = len(image_paths)

    # 결과 저장용
    results = []

    # 이미 처리된 이미지 확인 (기존 CSV가 있으면 로드)
    csv_path = os.path.join(output_dir, "lineart_comparison_results.csv")
    processed_images = set()
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        processed_images = set(existing_df['image'].unique())
        results = existing_df.to_dict('records')  # 기존 결과 유지
        print(f"✓ Found existing results: {len(processed_images)} images already processed")

    # Gemini 스타일 프롬프트
    style_prompt = STYLE_PROMPTS.get(gemini_style, STYLE_PROMPTS["일반"])

    # 각 이미지에 대해 3가지 방법 적용
    for i, img_path in enumerate(tqdm(image_paths, desc="Processing images")):
        img_name = Path(img_path).stem

        # 이미 처리된 이미지 스킵
        if img_name in processed_images:
            print(f"\n[{i+1}/{num_images}] Skipping (already processed): {img_name}")
            continue

        print(f"\n[{i+1}/{num_images}] Processing: {img_name}")

        # 1. Canny + Otsu
        print("  → Canny + Otsu...")
        try:
            canny_output = os.path.join(canny_dir, f"{img_name}_canny.png")
            if not os.path.exists(canny_output):
                generate_lineart_canny(img_path, canny_output)

            # 메트릭 계산
            canny_strokes = extract_strokes_from_lineart(canny_output)
            canny_img = cv2.imread(canny_output, cv2.IMREAD_GRAYSCALE)

            canny_continuity = calculate_line_continuity(canny_strokes)
            canny_smoothness = calculate_line_smoothness(canny_strokes)
            canny_straightness = calculate_stroke_straightness(canny_strokes)
            canny_noise = calculate_noise_ratio(canny_img)
            canny_coherence = calculate_semantic_coherence(canny_continuity, canny_noise)

            results.append({
                'image': img_name,
                'method': 'Canny+Otsu',
                'line_continuity': canny_continuity,
                'line_smoothness': canny_smoothness,
                'stroke_straightness': canny_straightness,
                'noise_ratio': canny_noise,
                'semantic_coherence': canny_coherence,
            })

            print(f"    Continuity: {canny_continuity:.1f}%, Smoothness: {canny_smoothness:.1f}, Straightness: {canny_straightness:.2f}, Noise: {canny_noise:.1f}%, Coherence: {canny_coherence}")

        except Exception as e:
            print(f"    ✗ Canny failed: {e}")

        # 2. DexiNed
        print("  → DexiNed (simplified)...")
        try:
            dexined_output = os.path.join(dexined_dir, f"{img_name}_dexined.png")
            if not os.path.exists(dexined_output):
                generate_lineart_dexined_simple(img_path, dexined_output)

            # 메트릭 계산
            dexined_strokes = extract_strokes_from_lineart(dexined_output)
            dexined_img = cv2.imread(dexined_output, cv2.IMREAD_GRAYSCALE)

            dexined_continuity = calculate_line_continuity(dexined_strokes)
            dexined_smoothness = calculate_line_smoothness(dexined_strokes)
            dexined_straightness = calculate_stroke_straightness(dexined_strokes)
            dexined_noise = calculate_noise_ratio(dexined_img)
            dexined_coherence = calculate_semantic_coherence(dexined_continuity, dexined_noise)

            results.append({
                'image': img_name,
                'method': 'DexiNed',
                'line_continuity': dexined_continuity,
                'line_smoothness': dexined_smoothness,
                'stroke_straightness': dexined_straightness,
                'noise_ratio': dexined_noise,
                'semantic_coherence': dexined_coherence,
            })

            print(f"    Continuity: {dexined_continuity:.1f}%, Smoothness: {dexined_smoothness:.1f}, Straightness: {dexined_straightness:.2f}, Noise: {dexined_noise:.1f}%, Coherence: {dexined_coherence}")

        except Exception as e:
            print(f"    ✗ DexiNed failed: {e}")

        # 3. Gemini 2.5 (Proposed)
        if use_gemini:
            print(f"  → Gemini 2.5 ({gemini_style} style)...")
            try:
                gemini_output = os.path.join(gemini_dir, f"{img_name}_gemini.png")

                if not os.path.exists(gemini_output):
                    # generate_best_lineart는 리스트를 받으므로 단일 이미지를 리스트로 전달
                    gemini_result = generate_best_lineart([img_path], style_prompt)

                    if gemini_result is not None:
                        # 결과를 gemini_dir로 복사
                        import shutil
                        shutil.copy(gemini_result, gemini_output)
                    else:
                        print("    ✗ Gemini failed to generate lineart")
                        continue

                # 메트릭 계산
                gemini_strokes = extract_strokes_from_lineart(gemini_output)
                gemini_img = cv2.imread(gemini_output, cv2.IMREAD_GRAYSCALE)

                gemini_continuity = calculate_line_continuity(gemini_strokes)
                gemini_smoothness = calculate_line_smoothness(gemini_strokes)
                gemini_straightness = calculate_stroke_straightness(gemini_strokes)
                gemini_noise = calculate_noise_ratio(gemini_img)
                gemini_coherence = calculate_semantic_coherence(gemini_continuity, gemini_noise)

                results.append({
                    'image': img_name,
                    'method': 'Gemini-2.5',
                    'line_continuity': gemini_continuity,
                    'line_smoothness': gemini_smoothness,
                    'stroke_straightness': gemini_straightness,
                    'noise_ratio': gemini_noise,
                    'semantic_coherence': gemini_coherence,
                })

                print(f"    Continuity: {gemini_continuity:.1f}%, Smoothness: {gemini_smoothness:.1f}, Straightness: {gemini_straightness:.2f}, Noise: {gemini_noise:.1f}%, Coherence: {gemini_coherence}")

            except Exception as e:
                print(f"    ✗ Gemini failed: {e}")
        else:
            print("  → Gemini 2.5 skipped (use_gemini=False)")

    # 결과 DataFrame 생성
    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        print("\n✗ No results generated. Please check errors above.")
        return None

    # 결과 저장
    csv_path = os.path.join(output_dir, "lineart_comparison_results.csv")
    save_results_to_csv(results_df, csv_path)

    # Table I 형식으로 출력
    print_table_I(results_df)

    # 시각화
    print("\nGenerating comparison plots...")
    create_comparison_plots(results_df, output_dir, experiment_type="lineart")

    # 요약 통계 출력
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(results_df.groupby('method')[['line_continuity', 'noise_ratio']].describe())

    print(f"\n✓ Experiment A completed!")
    print(f"  Results saved to: {output_dir}")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Experiment A: Lineart Generation Quality Comparison"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset directory with input images"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/experiment_A",
        help="Output directory for results"
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=50,
        help="Number of images to process (default: 50)"
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Skip Gemini API calls (for testing without API key)"
    )
    parser.add_argument(
        "--gemini-style",
        type=str,
        default="일반",
        choices=["일반", "지브리", "웹툰", "팝아트"],
        help="Gemini lineart style"
    )
    parser.add_argument(
        "--download-celeba",
        action="store_true",
        help="Download CelebA dataset first"
    )

    args = parser.parse_args()

    # CelebA 다운로드 (옵션)
    if args.download_celeba:
        print("Attempting to download CelebA dataset...")
        dataset_paths = download_celeba_dataset(args.dataset, num_images=args.num_images)
        if len(dataset_paths) == 0:
            print("Please download dataset manually and run again.")
            return

    # 실험 실행
    results_df = run_lineart_comparison(
        dataset_dir=args.dataset,
        output_dir=args.output,
        num_images=args.num_images,
        use_gemini=not args.no_gemini,
        gemini_style=args.gemini_style,
    )

    if results_df is not None:
        print("\n✓ All done!")


if __name__ == "__main__":
    main()
