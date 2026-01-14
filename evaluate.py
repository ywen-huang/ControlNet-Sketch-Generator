import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def calculate_edge_score(original_path, generated_path):
    img_orig = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    img_gen = cv2.imread(generated_path, cv2.IMREAD_GRAYSCALE)
    img_gen = cv2.resize(img_gen, (img_orig.shape[1], img_orig.shape[0]))

    # 提取两者边缘
    edge_orig = cv2.Canny(img_orig, 100, 200)
    edge_gen = cv2.Canny(img_gen, 100, 200)

    # 计算 SSIM (结构相似性)
    score, _ = ssim(edge_orig, edge_gen, full=True)
    return score


if __name__ == "__main__":
    s = calculate_edge_score("image_1.jpeg", "output_sketch_s0.5_image_1.jpeg")
    print(f"Edge Consistency Score (SSIM): {s:.4f}")
    s = calculate_edge_score("image_1.jpeg", "output_sketch_s0.75_image_1.jpeg")
    print(f"Edge Consistency Score (SSIM): {s:.4f}")
    s = calculate_edge_score("image_1.jpeg", "output_sketch_s1.25_image_1.jpeg")
    print(f"Edge Consistency Score (SSIM): {s:.4f}")
    s = calculate_edge_score("image_1.jpeg", "output_sketch_s1.0_image_1.jpeg")
    print(f"Edge Consistency Score (SSIM): {s:.4f}")