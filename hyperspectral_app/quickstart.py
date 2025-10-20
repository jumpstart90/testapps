#!/usr/bin/env python3
"""
Quick Start Script for Hyperspectral Analysis Platform

This script demonstrates an end-to-end workflow:
1. Load dataset (Indian Pines)
2. Preprocess (normalize, PCA, create patches)
3. Train CNN+MLP model
4. Validate and create classification maps
5. Train and run anomaly detection
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import DatasetLoader
from preprocessing import HyperspectralPreprocessor
from model import HyperspectralCNN
from anomaly_detector import AnomalyDetector
from utils import (
    plot_training_history,
    plot_classification_map,
    plot_anomaly_heatmap,
    plot_pca_variance,
    save_preprocessed_data
)

def main():
    print("="*80)
    print("🛰️  HYPERSPECTRAL ANALYSIS PLATFORM - QUICKSTART")
    print("="*80)
    
    # Configuration
    DATASET_NAME = 'IndianPines'
    PATCH_SIZE = 5
    N_COMPONENTS = 30
    TEST_SIZE = 0.3
    LEARNING_RATE = 0.001
    EPOCHS = 50  # Reduced for quick demo
    BATCH_SIZE = 64
    ANOMALY_METHOD = 'autoencoder'
    
    output_dir = Path('./hyperspectral_app/outputs')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load Dataset
    print("\n[1/5] 📊 Loading dataset...")
    print(f"Dataset: {DATASET_NAME}")
    
    loader = DatasetLoader()
    img, gt = loader.load_dataset(dataset_name=DATASET_NAME)
    
    print(f"✓ Image shape: {img.shape}")
    print(f"✓ Ground truth shape: {gt.shape}")
    print(f"✓ Number of classes: {len(np.unique(gt)) - 1}")
    print(f"✓ Labeled pixels: {np.sum(gt > 0)}")
    
    # Step 2: Preprocessing
    print("\n[2/5] 🔧 Preprocessing data...")
    print(f"Patch size: {PATCH_SIZE}x{PATCH_SIZE}")
    print(f"PCA components: {N_COMPONENTS}")
    print(f"Test size: {TEST_SIZE}")
    
    preprocessor = HyperspectralPreprocessor(
        n_components=N_COMPONENTS,
        patch_size=PATCH_SIZE,
        test_size=TEST_SIZE
    )
    
    result = preprocessor.preprocess_pipeline(img, gt)
    
    X_train = result['X_train']
    X_test = result['X_test']
    y_train = result['y_train']
    y_test = result['y_test']
    img_pca = result['img_pca']
    n_classes = result['n_classes']
    
    print(f"✓ Training samples: {len(X_train)}")
    print(f"✓ Test samples: {len(X_test)}")
    print(f"✓ Number of classes: {n_classes}")
    print(f"✓ Patch shape: {X_train.shape[1:]}")
    
    # Save PCA variance plot
    fig = plot_pca_variance(preprocessor.pca, save_path=output_dir / 'pca_variance.png')
    plt.close(fig)
    print(f"✓ PCA variance plot saved to {output_dir / 'pca_variance.png'}")
    
    # Save preprocessed data
    preprocessed_dir = output_dir / 'preprocessed'
    save_preprocessed_data({
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }, preprocessed_dir)
    print(f"✓ Preprocessed data saved to {preprocessed_dir}")
    
    # Step 3: Train Model
    print("\n[3/5] 🤖 Training CNN+MLP model...")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    
    model = HyperspectralCNN(
        patch_size=PATCH_SIZE,
        n_bands=N_COMPONENTS,
        n_classes=n_classes,
        learning_rate=LEARNING_RATE
    )
    
    model.build_model()
    print("\n📋 Model Architecture:")
    model.summary()
    
    # Train
    checkpoint_path = output_dir / 'models' / 'best_model.h5'
    checkpoint_path.parent.mkdir(exist_ok=True)
    
    print("\n🏋️  Training in progress...")
    history = model.train(
        X_train, y_train,
        X_test, y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        checkpoint_path=str(checkpoint_path)
    )
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\n✓ Test Loss: {test_loss:.4f}")
    print(f"✓ Test Accuracy: {test_acc*100:.2f}%")
    
    # Save training history plot
    fig = plot_training_history(history, save_path=output_dir / 'training_history.png')
    plt.close(fig)
    print(f"✓ Training history saved to {output_dir / 'training_history.png'}")
    
    # Save final model
    final_model_path = output_dir / 'models' / 'final_model.h5'
    model.save_model(str(final_model_path))
    print(f"✓ Model saved to {final_model_path}")
    
    # Step 4: Generate Classification Map
    print("\n[4/5] 📈 Generating classification map...")
    
    all_patches = preprocessor.create_all_patches(img_pca)
    predictions = model.predict(all_patches, batch_size=256)
    class_predictions = np.argmax(predictions, axis=1)
    
    from utils import create_classification_map
    classification_map = create_classification_map(class_predictions, img.shape)
    
    # Calculate accuracy for labeled pixels
    gt_flat = gt.flatten()
    pred_flat = classification_map.flatten()
    mask = gt_flat > 0
    accuracy = np.mean((gt_flat[mask] - 1) == pred_flat[mask])
    
    print(f"✓ Overall Accuracy (labeled pixels): {accuracy*100:.2f}%")
    
    # Save classification maps
    fig_gt = plot_classification_map(gt, title='Ground Truth', 
                                     save_path=output_dir / 'ground_truth.png')
    plt.close(fig_gt)
    
    fig_pred = plot_classification_map(classification_map, title='Predicted Classification',
                                       save_path=output_dir / 'classification_map.png')
    plt.close(fig_pred)
    
    print(f"✓ Ground truth map saved to {output_dir / 'ground_truth.png'}")
    print(f"✓ Classification map saved to {output_dir / 'classification_map.png'}")
    
    # Step 5: Anomaly Detection
    print(f"\n[5/5] 🔍 Running anomaly detection ({ANOMALY_METHOD})...")
    
    detector = AnomalyDetector(method=ANOMALY_METHOD, contamination=0.1)
    
    if ANOMALY_METHOD == 'autoencoder':
        print("Training autoencoder...")
        detector.train(X_train, epochs=30, batch_size=64)
    else:
        detector.train(X_train)
    
    print("Detecting anomalies...")
    anomalies, scores = detector.detect(all_patches)
    
    anomaly_count = np.sum(anomalies)
    anomaly_rate = (anomaly_count / len(anomalies)) * 100
    
    print(f"✓ Anomalies detected: {anomaly_count} pixels")
    print(f"✓ Anomaly rate: {anomaly_rate:.2f}%")
    
    # Save anomaly heatmap
    fig_anomaly = plot_anomaly_heatmap(
        scores, img.shape,
        title=f'Anomaly Detection - {ANOMALY_METHOD.upper()}',
        save_path=output_dir / 'anomaly_heatmap.png'
    )
    plt.close(fig_anomaly)
    print(f"✓ Anomaly heatmap saved to {output_dir / 'anomaly_heatmap.png'}")
    
    # Binary anomaly map
    anomaly_map = anomalies.reshape(img.shape[:2])
    fig_binary, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(anomaly_map, cmap='RdYlGn_r')
    ax.set_title('Binary Anomaly Map', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.savefig(output_dir / 'anomaly_binary_map.png', dpi=150, bbox_inches='tight')
    plt.close(fig_binary)
    print(f"✓ Binary anomaly map saved to {output_dir / 'anomaly_binary_map.png'}")
    
    # Summary
    print("\n" + "="*80)
    print("✅ QUICKSTART COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nAll outputs saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("  • pca_variance.png - PCA explained variance")
    print("  • training_history.png - Training curves")
    print("  • ground_truth.png - Ground truth labels")
    print("  • classification_map.png - Model predictions")
    print("  • anomaly_heatmap.png - Anomaly scores")
    print("  • anomaly_binary_map.png - Binary anomaly map")
    print(f"  • models/final_model.h5 - Trained model")
    print(f"  • preprocessed/ - Preprocessed data arrays")
    print("\nTo run the interactive Streamlit app:")
    print("  streamlit run hyperspectral_app/app.py --server.port 8502")
    print("\n" + "="*80)

if __name__ == '__main__':
    main()
