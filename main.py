import argparse
import os
from extractor import Dinov2Extractor
from analysis import AffordanceAnalyzer
from visualize import plot_results

def main(image_path, output_dir=".", model_size="vits14"):
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found.")
        return

    print(f"\n--- Processing Image: {image_path} ---")
    
    # 1. Feature Extraction (The Surgery)
    extractor = Dinov2Extractor(model_size=model_size)
    img, inputs = extractor.load_and_preprocess(image_path)
    
    print("\nExtracting patch tokens via DINOv2 Forward Pass...")
    patch_tokens = extractor.extract_patch_tokens(inputs)
    
    # Output token tensor properties
    w, h = img.size
    w_patches = w // 14
    h_patches = h // 14
    
    print(f"Spatial Grid Dimensions: {w_patches} x {h_patches} (Total: {w_patches * h_patches} patches)")
    print(f"Extracted Patch Feature Tensor Shape: {patch_tokens.shape}")
    
    # 2. Dimensionality Reduction & Analysis (The Math)
    print("\nRunning PCA Dimensionality Reduction and Unsupervised K-Means clustering...")
    analyzer = AffordanceAnalyzer(n_pca_components=3, n_clusters=4)
    pca_rgb, fg_mask, kmeans_map, _ = analyzer.process_features(patch_tokens, h_patches, w_patches)
    
    # 3. Generating Visualization (The "Research Vibe")
    print("\nGenerating paper-ready deliverable plot...")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_filename = os.path.join(output_dir, f"affordances_{os.path.basename(image_path)}")
    plot_results(img, pca_rgb, fg_mask, kmeans_map, output_path=output_filename)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unsupervised Affordance Discovery via DINOv2 Feature PCA")
    parser.add_argument("image", help="Path to input image (e.g., 'hammer.jpg')")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory for output visualizations")
    args = parser.parse_args()
    
    main(args.image, args.output_dir)
