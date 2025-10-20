# 🛰️ Hyperspectral Anomaly Detection & Classification Platform

A comprehensive, end-to-end platform for hyperspectral image analysis using deep learning. Perform pixel-wise classification with CNN+MLP architecture and detect anomalies using advanced algorithms.

## 🌟 Features

### 1. **Data Loading**
- **Pre-configured Datasets**: Automatic download of popular hyperspectral datasets
  - Indian Pines
  - Pavia Center & Pavia University
  - Kennedy Space Center (KSC)
  - Botswana
- **Custom Upload**: Support for custom .mat files (image + ground truth)

### 2. **Preprocessing Pipeline**
- Spectral band normalization (StandardScaler)
- PCA-based dimensionality reduction
- Sliding window patch extraction for spatial context
- Automated train-test splitting with stratification

### 3. **Deep Learning Classification**
- **CNN + MLP Architecture**:
  - Convolutional layers for spatial-spectral feature extraction
  - Batch normalization & dropout for regularization
  - Multi-layer perceptron classifier
  - Configurable parameters (patch size, PCA components, learning rate)

- **Training Features**:
  - Dynamic learning rate scheduling (ReduceLROnPlateau)
  - Early stopping to prevent overfitting
  - Model checkpointing (saves best model)
  - Real-time training visualization

### 4. **Anomaly Detection**
Multiple methods available:
- **Autoencoder**: Deep learning-based reconstruction error
- **One-Class SVM**: Kernel-based anomaly detection
- **Isolation Forest**: Ensemble-based anomaly detection

### 5. **Visualization & Analysis**
- Classification maps with color-coded classes
- Anomaly heatmaps and binary maps
- PCA explained variance plots
- Training history curves (loss & accuracy)
- Confusion matrices
- Ground truth comparison

## 🚀 Quick Start

### Option 1: Interactive Streamlit App

The Streamlit app is already running! Access it at:
```
http://localhost:8502
```

Or run manually:
```bash
streamlit run /app/hyperspectral_app/app.py --server.port 8502
```

### Option 2: Automated Pipeline (Quickstart Script)

Run the complete end-to-end pipeline with a single command:

```bash
cd /app
python hyperspectral_app/quickstart.py
```

This will:
1. Download and load the Indian Pines dataset
2. Preprocess the data (normalize, PCA, create patches)
3. Train the CNN+MLP classification model
4. Generate classification maps
5. Train and run anomaly detection
6. Save all outputs and visualizations

**Outputs are saved to**: `/app/hyperspectral_app/outputs/`

## 📁 Project Structure

```
hyperspectral_app/
├── app.py                    # Main Streamlit application
├── quickstart.py            # Automated end-to-end pipeline
├── data_loader.py           # Dataset loading and management
├── preprocessing.py         # Data preprocessing utilities
├── model.py                 # CNN+MLP model architecture
├── anomaly_detector.py      # Anomaly detection algorithms
├── utils.py                 # Visualization and helper functions
├── datasets/                # Downloaded datasets
├── models/                  # Trained model checkpoints
└── outputs/                 # Generated visualizations and results
```

## 🎯 Usage Workflow

### 1. Data Loading
```python
from data_loader import DatasetLoader

loader = DatasetLoader()
img, gt = loader.load_dataset(dataset_name='IndianPines')
```

### 2. Preprocessing
```python
from preprocessing import HyperspectralPreprocessor

preprocessor = HyperspectralPreprocessor(
    n_components=30,
    patch_size=5,
    test_size=0.3
)

result = preprocessor.preprocess_pipeline(img, gt)
X_train, y_train = result['X_train'], result['y_train']
X_test, y_test = result['X_test'], result['y_test']
```

### 3. Model Training
```python
from model import HyperspectralCNN

model = HyperspectralCNN(
    patch_size=5,
    n_bands=30,
    n_classes=16,
    learning_rate=0.001
)

model.build_model()
history = model.train(X_train, y_train, X_test, y_test, epochs=100)
```

### 4. Classification
```python
# Create patches for all pixels
all_patches = preprocessor.create_all_patches(img_pca)

# Predict
predictions = model.predict(all_patches)
class_predictions = np.argmax(predictions, axis=1)

# Create classification map
classification_map = class_predictions.reshape(img.shape[:2])
```

### 5. Anomaly Detection
```python
from anomaly_detector import AnomalyDetector

detector = AnomalyDetector(method='autoencoder', contamination=0.1)
detector.train(X_train, epochs=50)

anomalies, scores = detector.detect(all_patches)
```

## ⚙️ Configuration Parameters

### Preprocessing
- `patch_size`: Spatial window size (3, 5, 7, 9, 11)
- `n_components`: PCA components (10-50)
- `test_size`: Train-test split ratio (0.1-0.5)

### Model Training
- `learning_rate`: Initial learning rate (0.0001-0.01)
- `epochs`: Maximum training epochs (10-200)
- `batch_size`: Training batch size (16, 32, 64, 128, 256)

### Anomaly Detection
- `method`: Detection algorithm (autoencoder, ocsvm, isolation_forest)
- `contamination`: Expected anomaly proportion (0.01-0.3)

## 📊 Model Architecture

```
Input: (patch_size, patch_size, n_bands)
    ↓
Conv2D(32) + BatchNorm + ReLU
    ↓
Conv2D(64) + BatchNorm + ReLU
    ↓
MaxPooling2D + Dropout(0.3)
    ↓
Conv2D(128) + BatchNorm + ReLU
    ↓
GlobalAveragePooling2D
    ↓
Dense(256) + ReLU + Dropout(0.5)
    ↓
Dense(128) + ReLU + Dropout(0.4)
    ↓
Dense(n_classes) + Softmax
    ↓
Output: Class probabilities
```

## 🎨 Streamlit App Features

The interactive web interface provides:

1. **Dark Theme with Red Highlights**: Modern, professional design
2. **Workflow-based Navigation**: Step-by-step guided process
3. **Real-time Progress Tracking**: Progress bars and status updates
4. **Interactive Visualizations**: Matplotlib plots embedded in UI
5. **Parameter Tuning**: Sliders and selectors for all hyperparameters
6. **Model Management**: Save/load trained models
7. **Export Results**: Download generated maps and visualizations

## 🔬 Supported Datasets

| Dataset | Image Size | Bands | Classes | Source |
|---------|-----------|-------|---------|--------|
| Indian Pines | 145×145 | 200 | 16 | AVIRIS sensor |
| Pavia Center | 1096×1096 | 102 | 9 | ROSIS sensor |
| Pavia University | 610×340 | 103 | 9 | ROSIS sensor |
| KSC | 512×614 | 176 | 13 | AVIRIS sensor |
| Botswana | 1476×256 | 145 | 14 | Hyperion sensor |

## 💡 Tips for Best Results

1. **Patch Size**: Larger patches (7-11) capture more spatial context but increase computation
2. **PCA Components**: 30-40 components typically retain 99%+ variance
3. **Training**: Use early stopping (patience=15) to prevent overfitting
4. **Anomaly Detection**: 
   - Autoencoder: Best for complex patterns
   - OCSVM: Fast, good for moderate datasets
   - Isolation Forest: Excellent for high-dimensional data

## 🐛 Troubleshooting

### Streamlit not accessible
```bash
# Check if running
sudo supervisorctl status streamlit

# Restart if needed
sudo supervisorctl restart streamlit

# Check logs
tail -f /var/log/supervisor/streamlit.err.log
```

### Out of Memory during training
- Reduce `batch_size` (try 32 or 16)
- Reduce `patch_size` (try 3 or 5)
- Reduce `n_components` (try 20)

### Model not converging
- Increase `learning_rate` to 0.005
- Increase `epochs` to 150
- Check data normalization

## 📚 References

- GitHub Repository: [Classification-of-Hyperspectral-Image](https://github.com/KonstantinosF/Classification-of-Hyperspectral-Image/)
- Datasets: [Hyperspectral Remote Sensing Scenes](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)

## 🛠️ Technology Stack

- **Deep Learning**: TensorFlow/Keras
- **Data Processing**: NumPy, Scikit-learn, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Web Interface**: Streamlit
- **File Handling**: h5py, scipy.io

## 📝 License

This platform is built for educational and research purposes.

---

**Built with ❤️ for hyperspectral image analysis**
