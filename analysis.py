import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import cv2

class AffordanceAnalyzer:
    def __init__(self, n_pca_components=3, n_clusters=4):
        self.n_pca_components = n_pca_components
        self.n_clusters = n_clusters
        self.pca = PCA(n_components=n_pca_components)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    def process_features(self, patch_tokens, h_patches, w_patches):
        """
        patch_tokens: tensor of shape (1, num_patches, hidden_dim)
        Returns PCA RGB image, Foreground Mask, and K-Means segmentation map.
        """
        # 1. Flatten the spatial dimensions
        # Tokens are (1, N, D), squeeze the batch dimension
        tokens = patch_tokens.squeeze(0).cpu().numpy() # Shape: (num_patches, hidden_dim)

        # 2. Apply PCA to reduce dimensionality to top 3 components for RGB
        pca_features = self.pca.fit_transform(tokens) # Shape: (num_patches, 3)

        # 3. Map PCA to RGB
        # Min-max normalization for each component to [0, 255]
        pca_features_normalized = np.zeros_like(pca_features)
        for i in range(self.n_pca_components):
            comp = pca_features[:, i]
            comp_min = comp.min()
            comp_max = comp.max()
            pca_features_normalized[:, i] = (comp - comp_min) / (comp_max - comp_min) * 255
        
        # Reshape to spatial grid: (H_patches, W_patches, 3)
        pca_rgb = pca_features_normalized.reshape((h_patches, w_patches, 3)).astype(np.uint8)

        # 4. Background Separation (Thresholding the first component)
        # The first PCA component usually captures the main object vs. background
        comp1_spatial = pca_features_normalized[:, 0].reshape((h_patches, w_patches)).astype(np.uint8)
        
        # Otsu's thresholding
        _, fg_mask = cv2.threshold(comp1_spatial, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Heuristic to invert if background is lighter (since background is often the largest area)
        if np.sum(fg_mask == 255) > np.sum(fg_mask == 0):
            fg_mask = cv2.bitwise_not(fg_mask)

        # 5. K-Means Clustering on the object parts
        # Clustering on top PCA features to group semantic parts
        clusters = self.kmeans.fit_predict(pca_features) # Shape: (num_patches,)
        kmeans_map = clusters.reshape((h_patches, w_patches))
        
        # Apply foreground mask to kmeans map (set background to -1)
        fg_mask_bool = (fg_mask == 255)
        kmeans_foreground = np.where(fg_mask_bool, kmeans_map, -1)

        return pca_rgb, fg_mask, kmeans_map, kmeans_foreground
