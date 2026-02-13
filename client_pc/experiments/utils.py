"""Utility functions for experiments."""

import os
import random
from pathlib import Path
from typing import List, Optional
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm


def download_celeba_dataset(output_dir: str, num_images: int = 50, seed: int = 42) -> List[str]:
    """
    CelebA 데이터셋에서 frontal face portraits 다운로드.

    Note: CelebA는 직접 다운로드가 제한적이므로, 대신 간단한 방법으로
    Kaggle API를 사용하거나 수동 다운로드 후 샘플링하는 방식 사용.

    Args:
        output_dir: 출력 디렉토리
        num_images: 다운로드할 이미지 개수
        seed: 랜덤 시드

    Returns:
        다운로드된 이미지 경로 리스트
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║  CelebA Dataset Download Instructions                          ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  CelebA 데이터셋은 다음 방법 중 하나로 준비해주세요:         ║
║                                                                ║
║  방법 1: Kaggle에서 다운로드                                  ║
║    1. https://www.kaggle.com/datasets/jessicali9530/celeba-dataset ║
║    2. img_align_celeba.zip 다운로드                           ║
║    3. {output_dir}에 압축 해제                                ║
║                                                                ║
║  방법 2: Google Drive (공식)                                  ║
║    1. https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8 ║
║    2. img_align_celeba.zip 다운로드                           ║
║    3. {output_dir}에 압축 해제                                ║
║                                                                ║
║  방법 3: 직접 준비한 이미지 사용                              ║
║    - {output_dir}에 얼굴 이미지 50장 이상 배치                ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
    """)

    # 이미 이미지가 있는지 확인
    existing_images = load_dataset(output_dir)

    if len(existing_images) >= num_images:
        print(f"✓ Found {len(existing_images)} images in {output_dir}")
        random.seed(seed)
        selected = random.sample(existing_images, num_images)
        print(f"✓ Selected {num_images} random images")
        return selected
    else:
        print(f"✗ Only found {len(existing_images)} images (need {num_images})")
        print(f"  Please download dataset to: {output_dir}")
        return []


def load_dataset(dataset_dir: str,
                 extensions: Optional[List[str]] = None,
                 max_images: Optional[int] = None) -> List[str]:
    """
    데이터셋 디렉토리에서 이미지 경로 리스트 로드.

    Args:
        dataset_dir: 데이터셋 디렉토리 경로
        extensions: 허용할 확장자 리스트 (None이면 모든 이미지)
        max_images: 최대 이미지 개수 (None이면 모두)

    Returns:
        이미지 경로 리스트 (절대 경로)
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']

    extensions = [ext.lower() for ext in extensions]

    image_paths = []

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"Warning: Directory does not exist: {dataset_dir}")
        return []

    for ext in extensions:
        # 재귀적으로 모든 하위 디렉토리 탐색
        image_paths.extend(dataset_path.rglob(f"*{ext}"))
        image_paths.extend(dataset_path.rglob(f"*{ext.upper()}"))

    # 절대 경로로 변환 및 정렬
    image_paths = sorted([str(p.absolute()) for p in image_paths])

    if max_images is not None and len(image_paths) > max_images:
        image_paths = image_paths[:max_images]

    return image_paths


def save_results_to_csv(results: pd.DataFrame, output_path: str):
    """
    실험 결과를 CSV 파일로 저장.

    Args:
        results: 결과 DataFrame
        output_path: 출력 CSV 파일 경로
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"✓ Results saved to: {output_path}")


def create_comparison_plots(results_df: pd.DataFrame,
                            output_dir: str,
                            experiment_type: str = "lineart"):
    """
    비교 결과를 시각화 (bar chart, box plot 등).

    Args:
        results_df: 결과 DataFrame
        output_dir: 출력 디렉토리
        experiment_type: "lineart" or "vectorization"
    """
    os.makedirs(output_dir, exist_ok=True)

    sns.set_style("whitegrid")
    sns.set_palette("husl")

    if experiment_type == "lineart":
        _create_lineart_plots(results_df, output_dir)
    elif experiment_type == "vectorization":
        _create_vectorization_plots(results_df, output_dir)
    else:
        raise ValueError(f"Unknown experiment type: {experiment_type}")


def _create_lineart_plots(results_df: pd.DataFrame, output_dir: str):
    """라인아트 비교 실험 시각화."""

    # 1. Bar chart: Line Continuity & Noise Ratio 비교
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Line Continuity
    ax1 = axes[0]
    methods = results_df['method'].unique()
    continuity_means = [results_df[results_df['method'] == m]['line_continuity'].mean()
                       for m in methods]
    continuity_stds = [results_df[results_df['method'] == m]['line_continuity'].std()
                      for m in methods]

    bars1 = ax1.bar(methods, continuity_means, yerr=continuity_stds, capsize=5, alpha=0.7)
    ax1.set_ylabel('Line Continuity (%)', fontsize=12)
    ax1.set_title('Line Continuity Comparison (↑ Higher is Better)', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3)

    # 값 표시
    for i, (bar, val) in enumerate(zip(bars1, continuity_means)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Noise Ratio
    ax2 = axes[1]
    noise_means = [results_df[results_df['method'] == m]['noise_ratio'].mean()
                   for m in methods]
    noise_stds = [results_df[results_df['method'] == m]['noise_ratio'].std()
                  for m in methods]

    bars2 = ax2.bar(methods, noise_means, yerr=noise_stds, capsize=5, alpha=0.7, color='coral')
    ax2.set_ylabel('Noise Ratio (%)', fontsize=12)
    ax2.set_title('Noise Ratio Comparison (↓ Lower is Better)', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, max(noise_means) * 1.3)
    ax2.grid(axis='y', alpha=0.3)

    # 값 표시
    for i, (bar, val) in enumerate(zip(bars2, noise_means)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lineart_comparison_bar.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/lineart_comparison_bar.png")

    # 2. Box plot: 분포 비교
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    sns.boxplot(data=results_df, x='method', y='line_continuity', ax=ax1)
    ax1.set_ylabel('Line Continuity (%)', fontsize=12)
    ax1.set_xlabel('Method', fontsize=12)
    ax1.set_title('Line Continuity Distribution', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[1]
    sns.boxplot(data=results_df, x='method', y='noise_ratio', ax=ax2)
    ax2.set_ylabel('Noise Ratio (%)', fontsize=12)
    ax2.set_xlabel('Method', fontsize=12)
    ax2.set_title('Noise Ratio Distribution', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lineart_comparison_boxplot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/lineart_comparison_boxplot.png")

    # 3. Semantic Coherence 분포 (pie chart)
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5))
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        method_data = results_df[results_df['method'] == method]
        coherence_counts = method_data['semantic_coherence'].value_counts()

        colors = {'Low': '#ff6b6b', 'Medium': '#ffd93d', 'High': '#6bcf7f'}
        pie_colors = [colors.get(level, '#cccccc') for level in coherence_counts.index]

        ax.pie(coherence_counts.values,
               labels=coherence_counts.index,
               autopct='%1.1f%%',
               startangle=90,
               colors=pie_colors,
               textprops={'fontsize': 11, 'fontweight': 'bold'})
        ax.set_title(f'{method}\nSemantic Coherence', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'semantic_coherence_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/semantic_coherence_distribution.png")


def _create_vectorization_plots(results_df: pd.DataFrame, output_dir: str):
    """벡터화 비교 실험 시각화."""

    # 1. Bar chart: Pen Travel Distance & Drawing Time 비교
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Pen Travel Distance
    ax1 = axes[0]
    methods = results_df['method'].unique()
    travel_means = [results_df[results_df['method'] == m]['pen_travel_distance'].mean()
                    for m in methods]
    travel_stds = [results_df[results_df['method'] == m]['pen_travel_distance'].std()
                   for m in methods]

    bars1 = ax1.bar(methods, travel_means, yerr=travel_stds, capsize=5, alpha=0.7)
    ax1.set_ylabel('Pen Travel Distance (mm)', fontsize=12)
    ax1.set_title('Pen Travel Distance Comparison (↓ Lower is Better)', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # 값 표시 및 개선율 계산
    baseline_travel = travel_means[0] if methods[0] == 'Naive' else travel_means[1]
    for i, (bar, val, method) in enumerate(zip(bars1, travel_means, methods)):
        height = bar.get_height()
        label = f'{val:.1f}mm'
        if method != 'Naive' and baseline_travel > 0:
            improvement = ((baseline_travel - val) / baseline_travel) * 100
            label += f'\n({improvement:+.1f}%)'
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                label,
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Drawing Time
    ax2 = axes[1]
    time_means = [results_df[results_df['method'] == m]['drawing_time'].mean()
                  for m in methods]
    time_stds = [results_df[results_df['method'] == m]['drawing_time'].std()
                 for m in methods]

    bars2 = ax2.bar(methods, time_means, yerr=time_stds, capsize=5, alpha=0.7, color='skyblue')
    ax2.set_ylabel('Total Drawing Time (minutes)', fontsize=12)
    ax2.set_title('Total Drawing Time Comparison (↓ Lower is Better)', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    # 값 표시 및 개선율 계산
    baseline_time = time_means[0] if methods[0] == 'Naive' else time_means[1]
    for i, (bar, val, method) in enumerate(zip(bars2, time_means, methods)):
        height = bar.get_height()
        label = f'{val:.2f}min'
        if method != 'Naive' and baseline_time > 0:
            improvement = ((baseline_time - val) / baseline_time) * 100
            label += f'\n({improvement:+.1f}%)'
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                label,
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'vectorization_comparison_bar.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/vectorization_comparison_bar.png")

    # 2. Box plot: 분포 비교
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    sns.boxplot(data=results_df, x='method', y='pen_travel_distance', ax=ax1)
    ax1.set_ylabel('Pen Travel Distance (mm)', fontsize=12)
    ax1.set_xlabel('Method', fontsize=12)
    ax1.set_title('Pen Travel Distance Distribution', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[1]
    sns.boxplot(data=results_df, x='method', y='drawing_time', ax=ax2)
    ax2.set_ylabel('Total Drawing Time (minutes)', fontsize=12)
    ax2.set_xlabel('Method', fontsize=12)
    ax2.set_title('Drawing Time Distribution', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'vectorization_comparison_boxplot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/vectorization_comparison_boxplot.png")


def print_table_I(results_df: pd.DataFrame):
    """
    논문 Table I 형식으로 출력.

    TABLE I
    COMPARISON OF LINE ART VECTORIZATION METHODS
    """
    print("\n" + "="*80)
    print("TABLE I")
    print("COMPARISON OF LINE ART VECTORIZATION METHODS")
    print("="*80)

    # 각 method별 평균 계산
    summary = results_df.groupby('method').agg({
        'line_continuity': 'mean',
        'noise_ratio': 'mean',
        'semantic_coherence': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'N/A'
    }).reset_index()

    # 헤더 출력
    print(f"{'Method':<25} | {'Line Continuity (↑)':<20} | {'Noise Ratio (↓)':<16} | {'Semantic Coherence':<18}")
    print("-" * 80)

    # 각 행 출력
    for _, row in summary.iterrows():
        method = row['method']
        continuity = row['line_continuity']
        noise = row['noise_ratio']
        coherence = row['semantic_coherence']

        print(f"{method:<25} | {continuity:>18.1f}% | {noise:>14.1f}% | {coherence:<18}")

    print("="*80 + "\n")


def print_vectorization_table(results_df: pd.DataFrame):
    """
    벡터화 비교 결과 테이블 출력.
    """
    print("\n" + "="*80)
    print("VECTORIZATION AND DRAWING PERFORMANCE COMPARISON")
    print("="*80)

    # 각 method별 평균 계산
    summary = results_df.groupby('method').agg({
        'pen_travel_distance': 'mean',
        'drawing_time': 'mean'
    }).reset_index()

    # Baseline 대비 개선율 계산
    baseline_idx = summary[summary['method'] == 'Naive'].index
    if len(baseline_idx) > 0:
        baseline_travel = summary.loc[baseline_idx[0], 'pen_travel_distance']
        baseline_time = summary.loc[baseline_idx[0], 'drawing_time']
    else:
        baseline_travel = None
        baseline_time = None

    # 헤더 출력
    print(f"{'Method':<20} | {'Pen Travel Distance':<30} | {'Total Drawing Time':<25}")
    print("-" * 80)

    # 각 행 출력
    for _, row in summary.iterrows():
        method = row['method']
        travel = row['pen_travel_distance']
        time = row['drawing_time']

        travel_str = f"{travel:.1f} mm"
        time_str = f"{time:.2f} min"

        # Naive가 아니고 baseline이 있으면 개선율 표시
        if method != 'Naive' and baseline_travel is not None:
            travel_improvement = ((baseline_travel - travel) / baseline_travel) * 100
            time_improvement = ((baseline_time - time) / baseline_time) * 100
            travel_str += f" ({travel_improvement:+.1f}%)"
            time_str += f" ({time_improvement:+.1f}%)"

        print(f"{method:<20} | {travel_str:<30} | {time_str:<25}")

    print("="*80 + "\n")


if __name__ == "__main__":
    # 테스트
    print("Testing utils.py...")

    # 테스트: 데이터셋 로딩
    test_dir = "/tmp/test_dataset"
    os.makedirs(test_dir, exist_ok=True)

    images = load_dataset(test_dir)
    print(f"Found {len(images)} images in {test_dir}")

    # 테스트: DataFrame 생성 및 시각화
    test_data = pd.DataFrame({
        'method': ['Canny+Otsu', 'DexiNed', 'Gemini-2.5'] * 10,
        'line_continuity': np.random.normal(60, 5, 10).tolist() +
                          np.random.normal(75, 5, 10).tolist() +
                          np.random.normal(92, 3, 10).tolist(),
        'noise_ratio': np.random.normal(18, 2, 10).tolist() +
                      np.random.normal(8, 1, 10).tolist() +
                      np.random.normal(1.5, 0.5, 10).tolist(),
        'semantic_coherence': ['Low'] * 10 + ['Medium'] * 10 + ['High'] * 10
    })

    print_table_I(test_data)

    print("✓ utils.py test completed!")
