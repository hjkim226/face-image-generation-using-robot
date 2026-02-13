# FIGUR: Face Image Generation Using Robot

This repository contains the implementation code for the paper "FIGUR: AI-Driven Collaborative Robotic System for Expressive Portrait Generation," accepted for ICAIIC 2026. FIGUR is an interactive system that integrates Multimodal Large Language Models (MLLMs) with collaborative robotics to generate personalized portrait drawings accompanied by expressive movements. The system combines real-time face detection, semantic abstraction, topological vectorization, and theatrical flourish gestures to enhance user engagement in human-robot interaction (HRI).

## Overview

FIGUR addresses limitations in traditional robotic drawing systems by incorporating AI-driven processing and expressive robotics. Key components include:

- **Real-time Face Detection**: Utilizes MediaPipe Face Mesh with frontal-gaze scoring to select optimal frames from 300 captured samples.
- **Semantic Abstraction**: Employs Gemini-2.5-Flash to transform webcam captures into single-stroke compatible line art under stylistic constraints.
- **Topological Vectorization**: Applies morphological skeletonization and a greedy nearest-neighbor heuristic to generate efficient, single-pixel width trajectories suitable for pen plotters, minimizing pen-travel distance.
- **Expressive Movements**: Implements movement primitives inspired by the ELEGNT framework, including post-drawing theatrical flourishes (e.g., sweeping circular gestures) to convey artistic intention.
- **Hardware Integration**: Designed for the Hanwha HCR-5 collaborative robot.

Experimental results demonstrate an average drawing completion time of 2.4 minutes with high line accuracy. User studies (N=32) show that theatrical movements significantly improve perceived robot creativity and user engagement compared to functional movements alone. The system supports rendering in distinct artistic styles.

**Keywords**: Human-robot interaction, physical AI, expressive robotics, collaborative robots, multimodal LLM.

For full details, refer to the paper abstract below or the published version (link to be added upon publication).

## Abstract

This paper presents FIGUR (Face Image Generation Using Robot), an interactive AI-enhanced robotic portrait system that integrates Multimodal Large Language Models (MLLMs) with collaborative robotics to generate personalized drawings with expressive movements. Unlike conventional systems that produce purely functional movements, FIGUR employs a pipeline combining Mediapipe for face detection, morphological skeletonization algorithm and greedy nearest-neighbor heuristic, resulting in positive user satisfaction feedback. The system employs an Hanwha HCR-5 collaborative robot and implements expressive movement primitives inspired by the ELEGNT framework [1], including artistic flourish gestures. Real-time face detection via MediaPipe Face Mesh with frontal-gaze scoring ensures optimal input quality by selecting the top-ranked frames from 300 captured samples. Experimental results show an average drawing completion time of 2.4 minutes with high line accuracy. User feedback (N=32) indicates that theatrical flourish movements enhance user engagement and perceived robot creativity compared to functional movements alone. The system also demonstrates the ability to render distinct artistic styles while minimizing pen-travel distance through trajectory optimization.

### INTRODUCTION

The integration of artificial intelligence with collaborative robotics has opened new possibilities for creative human-robot interaction (HRI). While industrial robots excel at repetitive precision tasks, their application in artistic and social contexts remains limited by purely functional movement paradigms that lack expressive qualities. Traditional robotic drawing systems face two critical limitations: (1) edge-detection algorithms produce noisy, fragmented lineart requiring extensive post-processing, and (2) purely functional robot movements create mechanical, uninspiring user experiences that fail to convey artistic intention or engage users emotionally. This paper addresses these challenges through FIGUR, a comprehensive system that makes three primary contributions:

#### A. Theatrical Flourish Implementation

Drawing on principles from performing arts and the ELEGNT framework from Apple for non-anthropomorphic robot expressiveness, we implement post-drawing theatrical flourish gestures—sweeping circular movements that mimic a conductor’s final hand stroke or a stage performer’s presentation bow. User studies demonstrate that these artistic flourishes increase perceived robot creativity and user engagement compared to purely functional movements.

#### B. Semantic Abstraction

The integration of Gemini-2.5-Flash to transform webcam captures into single-stroke compatible line art, adhering to specific stylistic constraints.

#### C. Topological Vectorization

A shift from boundary tracing to morphological skeletonization, ensuring single-pixel width trajectories suitable for pen plotters.

## Installation

  See [link](/client_pc/README.md) for more details.

   Note: This repository requires access to hardware such as the Hanwha HCR-5 robot and a webcam. Ensure compatible drivers and APIs are installed.

## Requirements

- Libraries: MediaPipe, OpenCV, NumPy, SciPy (see `requirements.txt` for full list)
- Hardware: Hanwha HCR-5 collaborative robot, compatible pen plotter attachment, webcam
- API Access: Gemini-2.5-Flash (or equivalent MLLM; API key required)

## Usage

1. Configure the system settings in `config.py`, including robot IP address, MLLM API key, and stylistic parameters.

2. Run the main pipeline:
   ```
   python main.py --input webcam --style default --flourish true
   ```

   - `--input`: Source for face capture (e.g., `webcam` or path to image file)
   - `--style`: Artistic style (e.g., `default`, `abstract`)
   - `--flourish`: Enable/disable theatrical movements (boolean)

3. The system will capture frames, process the image, generate trajectories, and execute the drawing on the robot.

For detailed examples and options, refer to the scripts in the `src/` directory.

## Citation

If you use this code in your research, please cite the paper:

```
@article{figur202x,
  title = {FIGUR: An Interactive AI-Enhanced Robotic Portrait System},
  author = {Your Name},
  journal = {Proceedings of International CS Conference},
  year = {202X},
  note = {Accepted for publication}
}
```

Will be replaced with the full citation once published.

## License

This project is licensed under the MIT License.
