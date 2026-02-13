# Robot-Drawable Line Art Generator

A Streamlit-based application that captures a face from a webcam and generates **robot-drawable black-and-white line art along with stroke-based vector (JSON) data** using the `gemini-2.5-flash-image-preview` image generation model.

The generated vector data can be visualized as a static reconstruction or replayed as a drawing-order GIF animation.

**Main entry point:** `portrait_line_simulator.py`

---

## Overview

This project provides an end-to-end pipeline:

1. Capture portrait images from a webcam.
2. Generate robot-friendly black-and-white line art using an image generation API.
3. Convert raster line art into stroke-based vector JSON data.
4. Optimize drawing order (greedy nearest neighbor heuristic).
5. Simulate robotic drawing as a static image or animated GIF.

The resulting JSON output is suitable for robotic arm drawing systems or other pen-plotter style hardware.

---

## Key Features

### 1. Webcam Face Capture

* Scans and lists available camera devices.
* Provides live preview for camera selection.
* Captures multiple frames from the selected device.
* Automatically selects the top-N most frontal face images.

### 2. AI-Based Line Art Generation

* Sends selected face images to the image generation API.
* Produces **black-and-white contour-only line art** suitable for robotic drawing.
* Designed to minimize shading and preserve drawable outlines.

### 3. Line Art → Vector (JSON) Conversion

* Performs contour analysis and skeletonization.
* Converts raster line art into **stroke-based vector JSON**.
* Applies a greedy nearest neighbor heuristic (TSP-like) to optimize pen travel distance.
* Outputs structured stroke data for downstream robotic control.

### 4. Drawing Simulation

From the generated JSON:

* Reconstructs a static image of the drawing.
* Generates a **drawing-order GIF animation**.
* Supports uploading externally provided JSON stroke files for simulation.

---

## System Requirements

* Python **3.11 or later** (recommended)
* A PC with a connected webcam (built-in laptop camera supported)
* Internet connection (for image generation API)
* macOS / Linux / Windows (OpenCV + MediaPipe supported environments)

---

## Installation

### 1. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Configuration

### 1. Copy `.env.example` to `.env`

The repository includes an example environment file:

```env
# Gemini / Image generation API key (issued from GCP or API provider)
# Copy this file to .env and fill in your actual key.
GEMINI_API_KEY=
```

Create your local configuration:

```bash
cp .env.example .env
```

### 2. Set Your API Key

Edit `.env`:

```env
GEMINI_API_KEY=YOUR_ACTUAL_API_KEY
```

In `portrait_line_simulator.py`, the key is loaded as follows:

```python
from dotenv import load_dotenv
import os

load_dotenv()

API_URL = "https://mlapi.run/5fbf5c99-6fe2-4096-9dd2-105db4563905/v1/images/generations"
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash-image-preview"

if not API_KEY:
    raise RuntimeError(
        "Environment variable GEMINI_API_KEY is not set. Please check your .env file."
    )
```

---

## Running the Application

After configuring the environment and installing dependencies:

```bash
streamlit run portrait_line_simulator.py
```

By default, the application will open at:

```
http://localhost:8501
```

---

## Application Workflow

### 1. Camera Selection

* Preview available cameras.
* Select the desired device from the interface.

### 2. Capture Configuration

Adjust parameters such as:

* Number of frames to capture
* Number of top frontal candidates (Top-N)

### 3. Capture and Line Art Generation

* Click the capture-and-generate button.
* Review selected frontal candidates (`best_0`, `best_1`, etc.).
* The image generation model produces line art.
* Generated line art is displayed in the UI.

### 4. Line Art → Vector JSON

* Trigger vectorization from the generated line art.
* Stroke JSON files are saved under the `strokes/` directory.
* Visualize results using:

  * Static reconstruction
  * Drawing-order GIF animation

### 5. External JSON Upload

* Upload a stroke JSON file.
* Reconstruct a static image.
* Replay drawing sequence as a GIF animation.

#### Example Output: Generated Line Art
![Generated Line Art](../data/example.png)

---

## Output Format (Stroke JSON)

The generated JSON contains stroke-based vector data:

* Each stroke consists of ordered 2D points.
* Coordinates are normalized or image-aligned depending on configuration.
* Stroke ordering is optimized to reduce non-drawing pen travel.

This format is directly adaptable to robotic arm controllers or pen plotter firmware with minimal post-processing.


## Intended Use Cases

* Robotic arm portrait drawing
* Pen-plotter line art generation
* Research experiments in raster-to-vector conversion
* Human-to-robot artistic interaction pipelines
* Computer vision + generative model integration demos