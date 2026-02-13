"""Gemini API 호출 모듈."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from PIL import Image

from core_logic import LINEART_DIR, SuppressStderr

from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("환경변수 GEMINI_API_KEY 가 설정되어 있지 않습니다.")

MODEL_NAME = "gemini-2.5-flash-image"

PROMPT = """
You are creating a pure black line-art portrait for an industrial robot arm to draw on A4 paper using a single pen. Never color the image.

Global constraints (must obey):
- Pure white background only.
- Only black line art, no grayscale or color.
- Use only outlines for visible subjects (face, hair, ears, eyes, eyebrows, nose, mouth, neck, shirt, etc.).
- Absolutely no fills, solid black areas, shading, hatching, stippling, gradients, or textures.
- Absolutely no coloring or filled areas of any kind.
- Lines must be clean, continuous, and vector-plotter friendly.
- Remove micro-details or text smaller than about 2mm in the final print.

If a feature is partially missing due to camera angle, cropping, or field-of-view limitations,
you may infer a natural continuation of that feature for a clean, coherent outline.

If no human face is clearly visible, draw a simple, fun line-art illustration appropriate to the scene
(still obeying all global constraints above).

If multiple people are visible, include all of them in the portrait.
"""

STYLE_PROMPTS = {
    "일반": """
Neutral technical pen drawing.
- Realistic human proportions.
- Medium detail in facial features and hair.
- Calm, neutral expression.
- no coloring or filled areas, consistent line thickness
""",
    "지브리": """
Studio Ghibli-inspired character design.
- Slightly larger, gentle eyes with soft round shapes.
- Simplified, smooth hair shapes, not too detailed.
- Soft, warm personality in the face, relaxed and friendly expression.
- Nose and mouth drawn with simple, minimal lines.
- no coloring or filled areas, consistent line thickness
""",
    "웹툰": """
Modern Korean webtoon style.
- Clean, crisp outlines with high clarity.
- Slightly stylized face: big clear eyes, sharp eyelashes, tidy eyebrows.
- Hair drawn in broad, clear clumps instead of many tiny strands.
- Light, expressive facial features; subtle emphasis on eyes and jawline.
- no coloring or filled areas, consistent line thickness
""",
    "팝아트": """
Pop-art poster style line drawing.
- Slightly exaggerated silhouette and facial angles to feel like a poster.
- Strong, confident line decisions; reduce small noisy details.
- Playful, energetic expression.
- no coloring or filled areas, consistent line thickness
""",
}


def call_gemini_lineart(input_path: str, style_prompt: str) -> str:
    # 입력 이미지 로드
    image = Image.open(input_path)

    # 프롬프트 구성
    prompt = f"""{PROMPT}

The *style* of the drawing should strongly follow the description below.
You must clearly reflect this style in the character design, face proportions,
line feeling, and level of simplification — while still obeying all global
constraints above and using only black outlines:

Style description:
{style_prompt}
"""

    # Gemini 클라이언트 생성 및 API 호출
    client = genai.Client(api_key=API_KEY)

    with SuppressStderr():
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prompt, image],
        )

    # 응답에서 이미지 추출
    generated_image = None
    for part in response.parts:
        if part.inline_data is not None:
            generated_image = part.as_image()
            break

    if generated_image is None:
        raise RuntimeError("Gemini API로부터 이미지를 받지 못했습니다.")

    # 결과 저장
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(LINEART_DIR, f"line_{base_name}.png")
    generated_image.save(out_path)
    return out_path


def generate_best_lineart(best_paths, style_prompt: str):
    success_map = {}

    with ThreadPoolExecutor(max_workers=len(best_paths)) as executor:
        future_to_path = {
            executor.submit(call_gemini_lineart, p, style_prompt): p
            for p in best_paths
        }

        for future in as_completed(future_to_path):
            src_path = future_to_path[future]
            try:
                out_path = future.result(timeout=60)  # 60초 타임아웃
                success_map[src_path] = out_path
            except Exception as e:
                print(f"    ✗ Gemini API failed for {src_path}: {e}")
                pass

    final_line_path = None
    for src_path in best_paths:
        if src_path in success_map:
            final_line_path = success_map[src_path]
            break

    return final_line_path
