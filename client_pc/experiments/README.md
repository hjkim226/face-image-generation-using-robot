# FIGUR Experiments

논문 실험 재현을 위한 코드입니다.

## 📋 실험 개요

### Experiment A: Lineart Generation Quality Comparison

3가지 라인아트 생성 방법 비교:
- **Canny + Otsu** (전통적 gradient-based method)
- **DexiNed** (Deep Learning-based edge detection)
- **Gemini 2.5 Flash** (MLLM-driven approach, Proposed)

평가 메트릭:
- **Line Continuity** (↑): stroke segments > 10px의 비율
- **Noise Ratio** (↓): isolated artifact pixels / structural edge pixels
- **Semantic Coherence**: Low/Medium/High (facial feature preservation)

### Experiment B: Vectorization and Drawing Performance

2가지 벡터화 방법 비교:
- **Naive** (raw contour extraction without optimization)
- **Proposed** (Morphological Skeletonization + Greedy Optimization)

평가 메트릭:
- **Pen Travel Distance** (mm): non-drawing movement in air
- **Total Drawing Time** (minutes)

## 🚀 실험 실행 방법

### 1. 데이터셋 준비

#### 방법 1: CelebA 다운로드 (권장)

```bash
# Kaggle에서 다운로드
# https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
# img_align_celeba.zip 다운로드 후:

mkdir -p ./dataset/celeba
unzip img_align_celeba.zip -d ./dataset/celeba/
```

#### 방법 2: 직접 준비한 이미지 사용

```bash
mkdir -p ./dataset/faces
# 얼굴 이미지 50장 이상을 ./dataset/faces에 복사
```

### 2. 환경 설정

```bash
# 필수 패키지 설치
pip install opencv-python numpy pandas matplotlib seaborn scikit-image tqdm pillow

# Gemini API 사용 시 (Experiment A)
pip install google-genai python-dotenv

# .env 파일에 API 키 설정
echo "GEMINI_API_KEY=your_api_key_here" > .env
```

### 3. Experiment A 실행

```bash
# 전체 실험 (Canny + DexiNed + Gemini)
python -m experiments.lineart_comparison \
  --dataset ./dataset/celeba \
  --output ./results/experiment_A \
  --num-images 50

# Gemini 없이 실행 (Canny + DexiNed만)
python -m experiments.lineart_comparison \
  --dataset ./dataset/celeba \
  --output ./results/experiment_A \
  --num-images 50 \
  --no-gemini

# 스타일 선택 (Gemini)
python -m experiments.lineart_comparison \
  --dataset ./dataset/celeba \
  --output ./results/experiment_A \
  --num-images 50 \
  --gemini-style 웹툰
```

### 4. Experiment B 실행

```bash
# Experiment A에서 생성된 라인아트 사용
python -m experiments.vectorization_comparison \
  --lineart ./results/experiment_A/lineart/gemini \
  --output ./results/experiment_B

# 모든 라인아트 사용 (Canny + DexiNed + Gemini)
python -m experiments.vectorization_comparison \
  --lineart ./results/experiment_A/lineart \
  --output ./results/experiment_B
```

### 5. 결과 확인

```bash
# Experiment A 결과
cat ./results/experiment_A/lineart_comparison_results.csv
open ./results/experiment_A/lineart_comparison_bar.png
open ./results/experiment_A/semantic_coherence_distribution.png

# Experiment B 결과
cat ./results/experiment_B/vectorization_comparison_results.csv
open ./results/experiment_B/vectorization_comparison_bar.png
```

## 📊 예상 결과 (논문 기반)

### Table I: Lineart Generation Quality

| Method              | Line Continuity (↑) | Noise Ratio (↓) | Semantic Coherence |
|---------------------|---------------------|-----------------|-------------------|
| Canny + Otsu        | 62.4%              | 18.5%           | Low               |
| DexiNed             | 78.1%              | 8.2%            | Medium            |
| Proposed (Gemini 2.5)| 94.3%             | 1.2%            | High              |

### Vectorization Performance

| Method     | Pen Travel Distance | Total Drawing Time |
|------------|--------------------|--------------------|
| Naive      | 1845.3 mm          | 3.1 min            |
| Proposed   | 1273.1 mm (-31%)   | 2.4 min (-23%)     |

## 📁 디렉토리 구조

```
experiments/
├── README.md                      # 이 파일
├── __init__.py
├── utils.py                       # 공통 유틸리티 (데이터 로딩, 시각화)
├── metrics.py                     # 평가 메트릭 함수들
├── lineart_comparison.py          # Experiment A 실행 스크립트
├── vectorization_comparison.py    # Experiment B 실행 스크립트
└── baselines/
    ├── __init__.py
    ├── canny_edge.py              # Canny + Otsu baseline
    ├── dexined_edge.py            # DexiNed baseline
    └── naive_vectorization.py     # Naive vectorization baseline
```

## 🛠️ 개별 모듈 테스트

### 메트릭 계산 테스트

```bash
python -m experiments.metrics
```

### Baseline 메서드 테스트

```bash
# Canny edge detection
python -m experiments.baselines.canny_edge ./path/to/image.jpg

# DexiNed
python -m experiments.baselines.dexined_edge ./path/to/image.jpg

# Naive vectorization
python -m experiments.baselines.naive_vectorization ./path/to/lineart.png
```

## 📝 Notes

### Gemini API 사용량

- Experiment A에서 이미지 1장당 1회 API 호출
- 50장 실험 시 총 50회 호출
- API 키가 없으면 `--no-gemini` 옵션 사용

### DexiNed 설치

- 첫 실행 시 자동으로 repository clone 및 weights 다운로드
- PyTorch 설치 필요: `pip install torch torchvision`
- 실패 시 simplified version (multi-scale Canny) fallback

### 계산 시간

- Experiment A (50장, Gemini 포함): 약 30-60분
  - Canny: ~10초/이미지
  - DexiNed: ~5초/이미지
  - Gemini: ~30초/이미지 (API 속도 의존)

- Experiment B: 약 5-10분
  - Vectorization은 빠름 (~1초/이미지)

## 🐛 문제 해결

### "No images found"

→ 데이터셋 경로 확인:
```bash
ls ./dataset/celeba/*.jpg | head -5
```

### "GEMINI_API_KEY not found"

→ .env 파일 설정:
```bash
echo "GEMINI_API_KEY=your_key" > .env
```

### DexiNed 실패

→ PyTorch 설치:
```bash
pip install torch torchvision
```

→ 또는 simplified version 사용 (자동 fallback)

## 📚 참고 자료

- [CelebA Dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
- [DexiNed GitHub](https://github.com/xavysp/DexiNed)
- [Gemini API Documentation](https://ai.google.dev/gemini-api/docs)

## ✅ TODO

- [ ] FFHQ 데이터셋 지원 추가
- [ ] GPU 가속 옵션 추가 (DexiNed)
- [ ] Batch processing 최적화
- [ ] Interactive visualization dashboard
