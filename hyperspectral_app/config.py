# Hyperspectral Analysis Platform - Configuration

# Global Variables (can be adjusted as needed)

# Data Parameters
DEFAULT_DATASET = 'IndianPines'
DATASETS_DIR = './hyperspectral_app/datasets'
OUTPUTS_DIR = './hyperspectral_app/outputs'
MODELS_DIR = './hyperspectral_app/models'

# Preprocessing Parameters
DEFAULT_PATCH_SIZE = 5  # Size of spatial window (3, 5, 7, 9, 11)
DEFAULT_PCA_COMPONENTS = 30  # Number of PCA components (10-50)
DEFAULT_TEST_SIZE = 0.3  # Train-test split ratio (0.1-0.5)
RANDOM_STATE = 42  # For reproducibility

# Model Training Parameters
DEFAULT_LEARNING_RATE = 0.001  # Initial learning rate (0.0001-0.01)
DEFAULT_EPOCHS = 100  # Maximum training epochs
DEFAULT_BATCH_SIZE = 64  # Training batch size (16, 32, 64, 128, 256)
EARLY_STOPPING_PATIENCE = 15  # Epochs to wait before early stopping
LR_REDUCE_PATIENCE = 5  # Epochs to wait before reducing learning rate
LR_REDUCE_FACTOR = 0.5  # Factor to reduce learning rate by
MIN_LEARNING_RATE = 1e-7  # Minimum learning rate

# Model Architecture
CNN_FILTERS = [32, 64, 128]  # Number of filters in each CNN layer
MLP_UNITS = [256, 128]  # Number of units in MLP layers
DROPOUT_RATES = [0.3, 0.5, 0.4]  # Dropout rates for regularization

# Anomaly Detection Parameters
DEFAULT_ANOMALY_METHOD = 'autoencoder'  # 'autoencoder', 'ocsvm', 'isolation_forest'
DEFAULT_CONTAMINATION = 0.1  # Expected proportion of anomalies (0.01-0.3)
AUTOENCODER_EPOCHS = 50  # Training epochs for autoencoder
AUTOENCODER_BATCH_SIZE = 64  # Batch size for autoencoder training

# Visualization Parameters
FIGURE_DPI = 150  # DPI for saved figures
COLORMAP_CLASSIFICATION = 'tab20'  # Colormap for classification maps
COLORMAP_ANOMALY = 'hot'  # Colormap for anomaly heatmaps

# Streamlit Configuration
STREAMLIT_PORT = 8502
STREAMLIT_THEME = 'dark'

# Dataset URLs (automatically downloaded)
DATASETS_CONFIG = {
    'PaviaC': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/e/e3/Pavia.mat', 
                 'http://www.ehu.eus/ccwintco/uploads/5/53/Pavia_gt.mat'],
        'img': 'Pavia.mat',
        'gt': 'Pavia_gt.mat'
    },
    'PaviaU': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat',
                 'http://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat'],
        'img': 'PaviaU.mat',
        'gt': 'PaviaU_gt.mat'
    },
    'KSC': {
        'urls': ['http://www.ehu.es/ccwintco/uploads/2/26/KSC.mat',
                 'http://www.ehu.es/ccwintco/uploads/a/a6/KSC_gt.mat'],
        'img': 'KSC.mat',
        'gt': 'KSC_gt.mat'
    },
    'IndianPines': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat',
                 'http://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat'],
        'img': 'Indian_pines_corrected.mat',
        'gt': 'Indian_pines_gt.mat'
    },
    'Botswana': {
        'urls': ['http://www.ehu.es/ccwintco/uploads/7/72/Botswana.mat',
                 'http://www.ehu.es/ccwintco/uploads/5/58/Botswana_gt.mat'],
        'img': 'Botswana.mat',
        'gt': 'Botswana_gt.mat',
    }
}
