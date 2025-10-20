# Hyperspectral Analysis Platform - Quick Start Guide

## 🚀 Getting Started

### Option 1: Interactive Streamlit Web Interface (RECOMMENDED)

The Streamlit app is already running and accessible at:
```
http://localhost:8502
```

**Features:**
- 📊 Interactive data loading and visualization
- 🔧 Real-time parameter tuning
- 🤖 Model training with progress tracking
- 📈 Classification maps and anomaly detection
- 💾 Model management and export

**Workflow Steps:**

1. **Data Loading** (Tab 1)
   - Choose between pre-configured datasets or upload custom .mat files
   - Visualize ground truth and dataset statistics

2. **Preprocessing** (Tab 2)
   - Configure PCA components and patch size
   - Apply normalization and dimensionality reduction
   - View PCA explained variance

3. **Training** (Tab 3)
   - Set hyperparameters (learning rate, epochs, batch size)
   - Train CNN+MLP model with real-time metrics
   - View training curves and confusion matrix

4. **Inference** (Tab 4)
   - Generate classification maps
   - Compare predictions with ground truth
   - Calculate overall accuracy

5. **Anomaly Detection** (Tab 5)
   - Choose detection method (Autoencoder, OCSVM, Isolation Forest)
   - Train anomaly detector
   - Visualize anomaly heatmaps

---

### Option 2: Automated Pipeline (Command Line)

Run the complete end-to-end workflow with a single command:

```bash
cd /app
python hyperspectral_app/quickstart.py
```

**This will:**
1. Download Indian Pines dataset
2. Preprocess data (normalize → PCA → patches)
3. Train CNN+MLP model (50 epochs)
4. Generate classification maps
5. Run anomaly detection
6. Save all outputs to `/app/hyperspectral_app/outputs/`

**Expected Runtime:** ~5-10 minutes (CPU)

**Outputs:**
- `pca_variance.png` - PCA explained variance
- `training_history.png` - Loss and accuracy curves
- `ground_truth.png` - Ground truth labels
- `classification_map.png` - Model predictions
- `anomaly_heatmap.png` - Anomaly scores
- `anomaly_binary_map.png` - Binary anomaly map
- `models/final_model.h5` - Trained model

---

## 📚 Python API Usage

### Basic Example

```python
from hyperspectral_app.data_loader import DatasetLoader
from hyperspectral_app.preprocessing import HyperspectralPreprocessor
from hyperspectral_app.model import HyperspectralCNN

# 1. Load dataset
loader = DatasetLoader()
img, gt = loader.load_dataset(dataset_name='IndianPines')

# 2. Preprocess
preprocessor = HyperspectralPreprocessor(
    n_components=30,
    patch_size=5,
    test_size=0.3
)
result = preprocessor.preprocess_pipeline(img, gt)

# 3. Train model
model = HyperspectralCNN(
    patch_size=5,
    n_bands=30,
    n_classes=result['n_classes'],
    learning_rate=0.001
)
model.build_model()
history = model.train(
    result['X_train'], result['y_train'],
    result['X_test'], result['y_test'],
    epochs=100,
    batch_size=64
)

# 4. Save model
model.save_model('./my_model.h5')
```

### Custom Dataset Example

```python
# Load custom .mat files
img, gt = loader.load_dataset(
    img_path='/path/to/image.mat',
    gt_path='/path/to/ground_truth.mat'
)
```

### Anomaly Detection Example

```python
from hyperspectral_app.anomaly_detector import AnomalyDetector

# Create detector
detector = AnomalyDetector(method='autoencoder', contamination=0.1)

# Train on normal samples
detector.train(result['X_train'], epochs=50)

# Detect anomalies
all_patches = preprocessor.create_all_patches(result['img_pca'])
anomalies, scores = detector.detect(all_patches)

# Reshape to image
anomaly_map = anomalies.reshape(img.shape[:2])
```

---

## 🎯 Tips for Best Results

### Preprocessing
- **Patch Size**: 
  - Smaller (3-5): Less context, faster training
  - Larger (7-11): More spatial info, slower training
  
- **PCA Components**:
  - Too few (<20): Loss of information
  - Optimal (30-40): Balance between speed and accuracy
  - Too many (>50): Overfitting risk, slower training

### Model Training
- **Learning Rate**:
  - Start with 0.001
  - If loss plateaus early, try 0.005
  - If training unstable, try 0.0001

- **Batch Size**:
  - Small (16-32): Better generalization, slower
  - Medium (64): Good balance
  - Large (128-256): Faster, may reduce accuracy

- **Early Stopping**:
  - Patience=15 (default) works well
  - Model automatically restores best weights

### Anomaly Detection
- **Method Selection**:
  - **Autoencoder**: Best for complex patterns, needs training
  - **OCSVM**: Fast, works well for moderate-sized datasets
  - **Isolation Forest**: Excellent for high dimensions, very fast

- **Contamination**:
  - Set to expected anomaly proportion
  - Typical range: 0.05-0.15 (5-15%)

---

## 🔧 Advanced Configuration

Edit `/app/hyperspectral_app/config.py` to customize:
- Default parameters
- Model architecture (filters, layers)
- Training callbacks
- Visualization settings

---

## 📊 Understanding Results

### Classification Accuracy
- **>95%**: Excellent
- **90-95%**: Good
- **<90%**: Consider:
  - Increasing patch size
  - More PCA components
  - Longer training
  - Data augmentation

### Anomaly Detection
- **Anomaly Rate**: Percentage of pixels flagged as anomalies
- **Heatmap**: Red/hot colors indicate high anomaly scores
- **Binary Map**: Clear distinction between normal (green) and anomaly (red)

---

## 🐛 Troubleshooting

### Streamlit Not Accessible
```bash
# Check status
sudo supervisorctl status streamlit

# Restart
sudo supervisorctl restart streamlit

# View logs
tail -f /var/log/supervisor/streamlit.err.log
```

### Out of Memory
```python
# Reduce these parameters:
batch_size = 32  # or 16
patch_size = 3  # or 5
n_components = 20  # or 25
```

### Poor Classification Results
1. Check data: Ensure correct image and ground truth files
2. Try larger patch size (7 or 9)
3. Increase training epochs (150-200)
4. Adjust learning rate (0.0005 or 0.005)

### Model Not Converging
1. Check learning rate (try 0.0001)
2. Increase epochs to 200
3. Reduce batch size to 32
4. Verify data normalization

---

## 📖 Additional Resources

- **Reference Paper**: [Classification of Hyperspectral Images](https://github.com/KonstantinosF/Classification-of-Hyperspectral-Image/)
- **Datasets**: [Hyperspectral Remote Sensing Scenes](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
- **TensorFlow Docs**: [https://www.tensorflow.org/](https://www.tensorflow.org/)

---

## 💡 Example Use Cases

1. **Agricultural Monitoring**: Identify crop health anomalies
2. **Mineral Exploration**: Detect geological anomalies
3. **Environmental Monitoring**: Track vegetation changes
4. **Quality Control**: Detect defects in manufacturing
5. **Security Applications**: Identify suspicious materials

---

## 🎓 Understanding the Architecture

### CNN Layers
- **Purpose**: Extract spatial-spectral features from patches
- **Conv2D(32)**: Learns low-level features
- **Conv2D(64)**: Learns mid-level features
- **Conv2D(128)**: Learns high-level features
- **GlobalAveragePooling**: Reduces spatial dimensions

### MLP Classifier
- **Dense(256)**: Feature combination
- **Dense(128)**: Further abstraction
- **Dense(n_classes)**: Final classification
- **Softmax**: Probability distribution

### Training Callbacks
- **EarlyStopping**: Stops when validation loss stops improving
- **ReduceLROnPlateau**: Reduces learning rate when stuck
- **ModelCheckpoint**: Saves best model automatically

---

**Need Help?** Check the logs, review configuration, or consult the code documentation.

**Happy Analyzing! 🛰️**
