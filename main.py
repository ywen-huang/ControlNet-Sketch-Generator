import cv2
import torch
import numpy as np
import argparse
import os
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image

# 全局配置
BASE_MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROLNET_ID = "lllyasviel/sd-controlnet-canny"

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def resize_with_aspect_ratio(image, max_side=768):
    #保持长宽比，并确保尺寸是8的倍数。
    w, h = image.size
    ratio = max_side / max(w, h)
    new_w = int(w * ratio)
    new_h = int(h * ratio)
    new_w = (new_w // 8) * 8
    new_h = (new_h // 8) * 8
    return image.resize((new_w, new_h), resample=Image.LANCZOS)

def get_canny_image(image, low_threshold=100, high_threshold=200):
    # 提取Canny边缘图作为ControlNet的输入条件
    image_np = np.array(image)
    canny_edge = cv2.Canny(image_np, low_threshold, high_threshold)
    canny_edge = canny_edge[:, :, None]
    canny_edge = np.concatenate([canny_edge, canny_edge, canny_edge], axis=2)
    return Image.fromarray(canny_edge)

def generate_sketch(args):
    device = get_device()
    print("Using device: {device}")

    # 1. 准备输入
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    init_image = load_image(args.input_path)
    init_image = resize_with_aspect_ratio(init_image, max_side=768)

    # 2. 生成Edge Map
    canny_image = get_canny_image(init_image, args.low_threshold, args.high_threshold)
    edge_save_path = f"output_edge_{os.path.basename(args.input_path)}"
    canny_image.save(edge_save_path)
    print("Saved edge map to: {edge_save_path}")

    # 3. 加载模型
    dtype = torch.float16 if device == "cuda" else torch.float32
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL_ID, controlnet=controlnet, torch_dtype=dtype, safety_checker=None
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload() if device == "cuda" else pipe.to(device)

    # 随机种子
    generator = None
    if args.seed != -1:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    # 4. 推理生成
    print(f"🎨 Generating sketch with scale={args.scale}...")
    output = pipe(
        args.prompt,
        image=canny_image,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        controlnet_conditioning_scale=args.scale,
        generator=generator
    ).images[0]

    return output


if __name__ == "__main__":
    # 可调整的参数
    parser = argparse.ArgumentParser(description="Sketch Generation with ControlNet")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input image")
    parser.add_argument("--prompt", type=str,
                        default="rough sketch, pencil drawing, graphite style, minimalist, white background, high quality",
                        help="Text prompt")
    parser.add_argument("--negative_prompt", type=str,
                        default="photo, color, realistic, 3d render, complex texture, watermark, ugly, crop, distortion",
                        help="Negative prompt")
    parser.add_argument("--scale", type=float, default=0.8, help="ControlNet conditioning scale (0.0 to 2.0)")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps")
    parser.add_argument("--low_threshold", type=int, default=100, help="Canny low threshold")
    parser.add_argument("--high_threshold", type=int, default=200, help="Canny high threshold")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (-1 for random)")

    args = parser.parse_args()

    try:
        result = generate_sketch(args)
        save_name = f"output_sketch_s{args.scale}_{os.path.basename(args.input_path)}"
        result.save(save_name)
        print("Result saved to: {save_name}")
    except Exception as e:
        print("Error: {e}")