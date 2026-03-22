import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def plot_results(original_img, pca_rgb, fg_mask, kmeans_map, output_path="affordance_results.png"):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Plot 1: Original Image
    axes[0].imshow(original_img)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis('off')

    # Dimensions for resizing patch grids back to original high-res image shape
    w, h = original_img.size

    # Plot 2: PCA False-Color Image
    # Nearest neighbor interpolation keeps patch boundaries crisp
    pca_img = Image.fromarray(pca_rgb).resize((w, h), Image.Resampling.NEAREST)
    axes[1].imshow(pca_img)
    axes[1].set_title("DINOv2 PCA Components (RGB)", fontsize=14)
    axes[1].axis('off')

    # Plot 3: Foreground Mask
    mask_img = Image.fromarray(fg_mask).resize((w, h), Image.Resampling.NEAREST)
    axes[2].imshow(mask_img, cmap='gray')
    axes[2].set_title("Object Mask (1st PCA thresholded)", fontsize=14)
    axes[2].axis('off')

    # Plot 4: K-Means Parts Map
    kmeans_img = Image.fromarray(kmeans_map.astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)
    axes[3].imshow(kmeans_img, cmap='tab20')
    axes[3].set_title("Semantic Parts (K-Means Clustering)", fontsize=14)
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', transparent=False)
    plt.close()
    print(f"Stunning visualization saved to {output_path}!")
