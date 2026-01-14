# Multimodal Task: Training-Free Controllable Sketch Generation

## 1. Project Overview
This project implements a training-free pipeline to generate high-quality freehand sketches from input images. In compliance with the multimodal task requirements, this solution focuses on achieving precise controllability over the generation process.
Instead of simple text-to-image generation, we leverage **ControlNet** combined with **Stable Diffusion** to preserve the structural integrity of the original image (via Canny edge detection) while applying various sketch styles through text prompts.

## 2. Methodology
The pipeline consists of two main stages:
1.  **Structure Extraction**: The input image is processed using the Canny edge detector to create a control map. This map locks the spatial composition.
2.  **Conditional Generation**: We use the `StableDiffusionControlNetPipeline`. The U-Net is conditioned on both:
    * The text prompt (semantics and style).
    * The Canny control map (structural guidance).

**Model Architecture:**
* **Base Model**: `runwayml/stable-diffusion-v1-5`
* **Control Model**: `lllyasviel/sd-controlnet-canny`

## 3. Environment Setup
### Prerequisites
* Python 3.8+，conda（recommended）
* PyTorch (CUDA recommended for performance, CPU/GPU supported)

### Installation
Install the required dependencies:
```bash
pip install -r requirements.txt
```

## 4. Usage

### Basic Execution

To generate a sketch from an image using default settings:

```bash
python main.py --input_path image_1.jpeg
```

### Advanced Configuration (Hyperparameters)

You can tune the generation process using command-line arguments:

```bash
python main.py --input_path image_1.jpeg --scale 0.8 --steps 50 --low_threshold 50 --high_threshold 150
```

**Parameters:**

* `--input_path`: Path to the source image (Required).
* `--scale`: ControlNet conditioning scale (0.0 - 2.0).
* `--steps`: Number of denoising inference steps (Default: 30). Higher steps generally yield better quality.
* `--low_threshold` / `--high_threshold`: Canny edge detection thresholds. Lower values detect more details/noise.
* `--prompt`: Textual prompts to achieve specific sketch styles.
1. Default: "rough sketch, pencil drawing, graphite style, minimalist, white background, high quality"
2. Clean Line Art: "continuous line drawing, clean lines, vector art style, technical illustration, black and white"
3. Architectural: "architectural blueprint, technical drawing, schematic, precise lines, ruler work"
4. Ink Texture: "ballpoint pen drawing, cross-hatching, ink sketch, blue ink, scribble style"

## 5. Evaluation Metrics

To quantitatively evaluate the "Precise Controllability" requirement:

**Edge Consistency Score (ECS)**
We measure the structural fidelity by calculating the **SSIM (Structural Similarity Index)** between:

1. The Canny edge map of the *input image*.
2. The Canny edge map of the *generated sketch*.

A higher SSIM score indicates that the generated sketch strictly adheres to the input structure, validating the effectiveness of the ControlNet implementation.

```

```