"""
Experiment B: Vectorization and Drawing Performance Comparison

논문 재현: Naive vs Proposed vectorization methods
- Naive: raw contour extraction without greedy sorting
- Proposed: Morphological Skeletonization + Greedy Optimization

평가 메트릭:
- Pen Travel Distance (mm)
- Total Drawing Time (minutes)
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.baselines.naive_vectorization import lineart_to_strokes_naive
from experiments.metrics import (
    calculate_pen_travel_distance,
    calculate_total_drawing_time,
    calculate_drawing_distance,
)
from experiments.utils import (
    create_comparison_plots,
    load_dataset,
    print_vectorization_table,
    save_results_to_csv,
)
from core_logic import lineart_to_strokes_json, map_strokes_to_paper_mm


def run_vectorization_comparison(
    lineart_dir: str,
    output_dir: str,
    paper_width_mm: float = 297.0,  # A4 landscape
    paper_height_mm: float = 210.0,
    margin_mm: float = 10.0,
    pen_speed: float = 50.0,  # mm/s
    travel_speed: float = 100.0,  # mm/s
):
    """
    B 실험 실행: Naive vs Proposed 벡터화 방법 비교.

    Args:
        lineart_dir: 라인아트 이미지 디렉토리
        output_dir: 결과 저장 디렉토리
        paper_width_mm: 종이 가로 길이 (mm)
        paper_height_mm: 종이 세로 길이 (mm)
        margin_mm: 여백 (mm)
        pen_speed: 그리기 속도 (mm/s)
        travel_speed: 이동 속도 (mm/s)

    Returns:
        결과 DataFrame
    """
    print("\n" + "="*80)
    print("EXPERIMENT B: VECTORIZATION AND DRAWING PERFORMANCE COMPARISON")
    print("="*80 + "\n")

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 라인아트 이미지 로드
    print(f"Loading lineart images from: {lineart_dir}")
    lineart_paths = load_dataset(lineart_dir)

    if len(lineart_paths) == 0:
        print(f"\n✗ No images found in {lineart_dir}")
        print("  Please run Experiment A first to generate lineart images.")
        return None

    print(f"✓ Found {len(lineart_paths)} lineart images")

    # 결과 저장용
    results = []

    # 각 라인아트에 대해 2가지 방법 적용
    for i, lineart_path in enumerate(tqdm(lineart_paths, desc="Processing lineart")):
        img_name = Path(lineart_path).stem

        print(f"\n[{i+1}/{len(lineart_paths)}] Processing: {img_name}")

        # 1. Naive vectorization (raw order, no greedy sorting)
        print("  → Naive vectorization...")
        try:
            naive_data = lineart_to_strokes_naive(lineart_path)

            # mm 좌표로 변환
            naive_strokes_mm = map_strokes_to_paper_mm(
                naive_data["strokes_norm"],
                image_width=naive_data["image_width"],
                image_height=naive_data["image_height"],
                paper_width_mm=paper_width_mm,
                paper_height_mm=paper_height_mm,
                margin_mm=margin_mm,
                flip_y=True,
            )

            # 메트릭 계산
            naive_travel = calculate_pen_travel_distance(naive_strokes_mm)
            naive_time = calculate_total_drawing_time(
                naive_strokes_mm,
                pen_speed=pen_speed,
                travel_speed=travel_speed
            )
            naive_drawing_dist = calculate_drawing_distance(naive_strokes_mm)

            results.append({
                'image': img_name,
                'method': 'Naive',
                'pen_travel_distance': naive_travel,
                'drawing_time': naive_time,
                'drawing_distance': naive_drawing_dist,
                'num_strokes': len(naive_strokes_mm),
            })

            print(f"    Travel: {naive_travel:.1f}mm, Time: {naive_time:.2f}min, Strokes: {len(naive_strokes_mm)}")

        except Exception as e:
            print(f"    ✗ Naive vectorization failed: {e}")

        # 2. Proposed method (with greedy sorting)
        print("  → Proposed vectorization (with greedy sorting)...")
        try:
            # core_logic.lineart_to_strokes_json uses greedy sorting
            _, proposed_data = lineart_to_strokes_json(lineart_path)

            # mm 좌표로 변환
            proposed_strokes_mm = map_strokes_to_paper_mm(
                proposed_data["strokes_norm"],
                image_width=proposed_data["image_width"],
                image_height=proposed_data["image_height"],
                paper_width_mm=paper_width_mm,
                paper_height_mm=paper_height_mm,
                margin_mm=margin_mm,
                flip_y=True,
            )

            # 메트릭 계산
            proposed_travel = calculate_pen_travel_distance(proposed_strokes_mm)
            proposed_time = calculate_total_drawing_time(
                proposed_strokes_mm,
                pen_speed=pen_speed,
                travel_speed=travel_speed
            )
            proposed_drawing_dist = calculate_drawing_distance(proposed_strokes_mm)

            results.append({
                'image': img_name,
                'method': 'Proposed',
                'pen_travel_distance': proposed_travel,
                'drawing_time': proposed_time,
                'drawing_distance': proposed_drawing_dist,
                'num_strokes': len(proposed_strokes_mm),
            })

            print(f"    Travel: {proposed_travel:.1f}mm, Time: {proposed_time:.2f}min, Strokes: {len(proposed_strokes_mm)}")

            # 개선율 계산
            if naive_travel > 0:
                improvement_travel = ((naive_travel - proposed_travel) / naive_travel) * 100
                improvement_time = ((naive_time - proposed_time) / naive_time) * 100
                print(f"    Improvement: Travel {improvement_travel:+.1f}%, Time {improvement_time:+.1f}%")

        except Exception as e:
            print(f"    ✗ Proposed vectorization failed: {e}")

    # 결과 DataFrame 생성
    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        print("\n✗ No results generated. Please check errors above.")
        return None

    # 결과 저장
    csv_path = os.path.join(output_dir, "vectorization_comparison_results.csv")
    save_results_to_csv(results_df, csv_path)

    # 테이블 형식으로 출력
    print_vectorization_table(results_df)

    # 시각화
    print("\nGenerating comparison plots...")
    create_comparison_plots(results_df, output_dir, experiment_type="vectorization")

    # 요약 통계 출력
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(results_df.groupby('method')[['pen_travel_distance', 'drawing_time']].describe())

    # 평균 개선율 계산
    print("\n" + "="*80)
    print("AVERAGE IMPROVEMENT (Proposed vs Naive)")
    print("="*80)

    naive_avg = results_df[results_df['method'] == 'Naive'][['pen_travel_distance', 'drawing_time']].mean()
    proposed_avg = results_df[results_df['method'] == 'Proposed'][['pen_travel_distance', 'drawing_time']].mean()

    if not naive_avg.empty and not proposed_avg.empty:
        travel_improvement = ((naive_avg['pen_travel_distance'] - proposed_avg['pen_travel_distance']) /
                             naive_avg['pen_travel_distance']) * 100
        time_improvement = ((naive_avg['drawing_time'] - proposed_avg['drawing_time']) /
                           naive_avg['drawing_time']) * 100

        print(f"Pen Travel Distance: {travel_improvement:+.1f}%")
        print(f"Total Drawing Time:  {time_improvement:+.1f}%")

    print(f"\n✓ Experiment B completed!")
    print(f"  Results saved to: {output_dir}")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Experiment B: Vectorization and Drawing Performance Comparison"
    )
    parser.add_argument(
        "--lineart",
        type=str,
        required=True,
        help="Lineart images directory (output from Experiment A)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/experiment_B",
        help="Output directory for results"
    )
    parser.add_argument(
        "--paper-width",
        type=float,
        default=297.0,
        help="Paper width in mm (default: 297 for A4 landscape)"
    )
    parser.add_argument(
        "--paper-height",
        type=float,
        default=210.0,
        help="Paper height in mm (default: 210 for A4 landscape)"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=10.0,
        help="Margin in mm (default: 10)"
    )
    parser.add_argument(
        "--pen-speed",
        type=float,
        default=50.0,
        help="Pen speed in mm/s (default: 50)"
    )
    parser.add_argument(
        "--travel-speed",
        type=float,
        default=100.0,
        help="Travel speed in mm/s (default: 100)"
    )

    args = parser.parse_args()

    # 실험 실행
    results_df = run_vectorization_comparison(
        lineart_dir=args.lineart,
        output_dir=args.output,
        paper_width_mm=args.paper_width,
        paper_height_mm=args.paper_height,
        margin_mm=args.margin,
        pen_speed=args.pen_speed,
        travel_speed=args.travel_speed,
    )

    if results_df is not None:
        print("\n✓ All done!")


if __name__ == "__main__":
    main()
