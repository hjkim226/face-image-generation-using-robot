"""
통합 실험 실행 스크립트

Experiment A와 B를 순차적으로 실행합니다.
"""

import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.lineart_comparison import run_lineart_comparison
from experiments.vectorization_comparison import run_vectorization_comparison
from experiments.utils import download_celeba_dataset


def run_all_experiments(
    dataset_dir: str,
    output_dir: str,
    num_images: int = 50,
    use_gemini: bool = True,
    download_dataset: bool = False,
):
    """
    모든 실험을 순차적으로 실행.

    Args:
        dataset_dir: 입력 이미지 디렉토리
        output_dir: 결과 저장 디렉토리
        num_images: 사용할 이미지 개수
        use_gemini: Gemini API 사용 여부
        download_dataset: 데이터셋 다운로드 여부
    """
    print("\n" + "="*80)
    print("FIGUR EXPERIMENTS - FULL PIPELINE")
    print("="*80 + "\n")

    # Step 0: 데이터셋 준비
    if download_dataset:
        print("Step 0: Dataset Preparation")
        print("-" * 80)
        dataset_paths = download_celeba_dataset(dataset_dir, num_images=num_images)

        if len(dataset_paths) == 0:
            print("\n✗ Dataset preparation failed.")
            print("  Please download dataset manually:")
            print("    1. https://www.kaggle.com/datasets/jessicali9530/celeba-dataset")
            print("    2. Extract to:", dataset_dir)
            return

    # Step 1: Experiment A - Lineart Generation Quality
    print("\n" + "="*80)
    print("Step 1: Experiment A - Lineart Generation Quality")
    print("="*80 + "\n")

    exp_a_output = os.path.join(output_dir, "experiment_A")

    results_a = run_lineart_comparison(
        dataset_dir=dataset_dir,
        output_dir=exp_a_output,
        num_images=num_images,
        use_gemini=use_gemini,
    )

    if results_a is None:
        print("\n✗ Experiment A failed. Stopping.")
        return

    # Step 2: Experiment B - Vectorization Performance
    print("\n" + "="*80)
    print("Step 2: Experiment B - Vectorization Performance")
    print("="*80 + "\n")

    # Gemini 라인아트가 있으면 사용, 없으면 모든 라인아트 사용
    lineart_dir = os.path.join(exp_a_output, "lineart", "gemini")
    if not os.path.exists(lineart_dir) or len(os.listdir(lineart_dir)) == 0:
        print(f"  Gemini lineart not found. Using all lineart methods.")
        lineart_dir = os.path.join(exp_a_output, "lineart")

    exp_b_output = os.path.join(output_dir, "experiment_B")

    results_b = run_vectorization_comparison(
        lineart_dir=lineart_dir,
        output_dir=exp_b_output,
    )

    if results_b is None:
        print("\n✗ Experiment B failed.")
        return

    # Summary
    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETED!")
    print("="*80 + "\n")

    print(f"Results saved to: {output_dir}")
    print("\nGenerated files:")
    print(f"  Experiment A:")
    print(f"    - {exp_a_output}/lineart_comparison_results.csv")
    print(f"    - {exp_a_output}/lineart_comparison_bar.png")
    print(f"    - {exp_a_output}/lineart_comparison_boxplot.png")
    print(f"    - {exp_a_output}/semantic_coherence_distribution.png")
    print(f"\n  Experiment B:")
    print(f"    - {exp_b_output}/vectorization_comparison_results.csv")
    print(f"    - {exp_b_output}/vectorization_comparison_bar.png")
    print(f"    - {exp_b_output}/vectorization_comparison_boxplot.png")

    print("\n✓ All experiments completed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description="Run all FIGUR experiments (A + B)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="./dataset/celeba",
        help="Dataset directory (default: ./dataset/celeba)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results",
        help="Output directory (default: ./results)"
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
        help="Skip Gemini API calls (for testing)"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download CelebA dataset first"
    )

    args = parser.parse_args()

    # 실행
    run_all_experiments(
        dataset_dir=args.dataset,
        output_dir=args.output,
        num_images=args.num_images,
        use_gemini=not args.no_gemini,
        download_dataset=args.download,
    )


if __name__ == "__main__":
    main()
