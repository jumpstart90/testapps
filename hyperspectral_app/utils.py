import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
from pathlib import Path

def plot_training_history(history, save_path=None):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

def create_classification_map(predictions, img_shape):
    """Create classification map from predictions"""
    classification_map = predictions.reshape(img_shape[:2])
    return classification_map

def plot_classification_map(classification_map, title='Classification Map', save_path=None):
    """Plot classification map"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(classification_map, cmap='tab20')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')
    
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

def plot_anomaly_heatmap(anomaly_scores, img_shape, title='Anomaly Heatmap', save_path=None):
    """Plot anomaly detection heatmap"""
    anomaly_map = anomaly_scores.reshape(img_shape[:2])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(anomaly_map, cmap='hot', interpolation='nearest')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Anomaly Score', rotation=270, labelpad=20, fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

def plot_pca_variance(pca, save_path=None):
    """Plot PCA explained variance"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(variance)
    
    ax.bar(range(1, len(variance) + 1), variance, alpha=0.6, label='Individual')
    ax.plot(range(1, len(variance) + 1), cumulative_variance, 'ro-', linewidth=2, label='Cumulative')
    
    ax.set_xlabel('Principal Component', fontsize=12)
    ax.set_ylabel('Explained Variance Ratio', fontsize=12)
    ax.set_title('PCA Explained Variance', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None):
    """Plot confusion matrix"""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names if class_names else range(len(cm)),
                yticklabels=class_names if class_names else range(len(cm)))
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

def save_preprocessed_data(data_dict, output_dir):
    """Save preprocessed data to disk"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for key, value in data_dict.items():
        if isinstance(value, np.ndarray):
            np.save(output_path / f"{key}.npy", value)
    
    return output_path

def load_preprocessed_data(input_dir):
    """Load preprocessed data from disk"""
    input_path = Path(input_dir)
    
    data_dict = {}
    for npy_file in input_path.glob('*.npy'):
        key = npy_file.stem
        data_dict[key] = np.load(npy_file)
    
    return data_dict
