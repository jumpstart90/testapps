import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class HyperspectralPreprocessor:
    def __init__(self, n_components=30, patch_size=5, test_size=0.3, random_state=42):
        self.n_components = n_components
        self.patch_size = patch_size
        self.test_size = test_size
        self.random_state = random_state
        self.pca = None
        self.scaler = StandardScaler()
    
    def normalize(self, img):
        """Normalize hyperspectral image"""
        h, w, bands = img.shape
        img_reshaped = img.reshape(-1, bands)
        img_normalized = self.scaler.fit_transform(img_reshaped)
        return img_normalized.reshape(h, w, bands)
    
    def apply_pca(self, img, fit=True):
        """Apply PCA dimensionality reduction"""
        h, w, bands = img.shape
        img_reshaped = img.reshape(-1, bands)
        
        if fit:
            self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
            img_pca = self.pca.fit_transform(img_reshaped)
        else:
            if self.pca is None:
                raise ValueError("PCA not fitted yet. Call with fit=True first.")
            img_pca = self.pca.transform(img_reshaped)
        
        return img_pca.reshape(h, w, self.n_components)
    
    def create_patches(self, img, gt):
        """Create sliding window patches for each pixel"""
        h, w, bands = img.shape
        pad = self.patch_size // 2
        
        # Pad the image
        img_padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
        
        patches = []
        labels = []
        positions = []
        
        for i in range(h):
            for j in range(w):
                if gt[i, j] > 0:  # Only labeled pixels
                    patch = img_padded[i:i+self.patch_size, j:j+self.patch_size, :]
                    patches.append(patch)
                    labels.append(gt[i, j] - 1)  # Convert to 0-indexed
                    positions.append((i, j))
        
        return np.array(patches), np.array(labels), positions
    
    def create_all_patches(self, img):
        """Create patches for all pixels (for inference)"""
        h, w, bands = img.shape
        pad = self.patch_size // 2
        
        img_padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
        
        patches = []
        for i in range(h):
            for j in range(w):
                patch = img_padded[i:i+self.patch_size, j:j+self.patch_size, :]
                patches.append(patch)
        
        return np.array(patches)
    
    def split_data(self, X, y, stratify=True):
        """Split data into train and test sets"""
        if stratify:
            return train_test_split(X, y, test_size=self.test_size, 
                                    random_state=self.random_state, stratify=y)
        else:
            return train_test_split(X, y, test_size=self.test_size, 
                                    random_state=self.random_state)
    
    def preprocess_pipeline(self, img, gt):
        """Complete preprocessing pipeline"""
        # Normalize
        img_normalized = self.normalize(img)
        
        # Apply PCA
        img_pca = self.apply_pca(img_normalized, fit=True)
        
        # Create patches
        X, y, positions = self.create_patches(img_pca, gt)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'img_pca': img_pca,
            'positions': positions,
            'n_classes': len(np.unique(y))
        }
