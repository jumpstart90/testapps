import streamlit as st
import numpy as np
import sys
from pathlib import Path
import tempfile
import matplotlib.pyplot as plt
from PIL import Image
import io

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import DatasetLoader, DATASETS_CONFIG
from preprocessing import HyperspectralPreprocessor
from model import HyperspectralCNN
from anomaly_detector import AnomalyDetector
from utils import (
    plot_training_history,
    plot_classification_map,
    plot_anomaly_heatmap,
    plot_pca_variance,
    plot_confusion_matrix,
    save_preprocessed_data,
    load_preprocessed_data
)

# Page configuration
st.set_page_config(
    page_title="Hyperspectral Analysis Platform",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme with red highlights
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #dc2626;
        --secondary-color: #1e293b;
        --background-dark: #0f172a;
        --text-light: #e2e8f0;
    }
    
    /* Custom styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    h1, h2, h3 {
        color: #dc2626 !important;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #dc2626 0%, #991b1b 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(220, 38, 38, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(220, 38, 38, 0.5);
    }
    
    .stSelectbox, .stSlider, .stNumberInput {
        background-color: rgba(30, 41, 59, 0.5);
        border-radius: 8px;
    }
    
    .uploadedFile {
        background-color: rgba(30, 41, 59, 0.3);
        border: 2px dashed #dc2626;
        border-radius: 8px;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.6);
        border-left: 4px solid #dc2626;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .stProgress > div > div {
        background-color: #dc2626;
    }
    
    /* Info boxes */
    .stInfo {
        background-color: rgba(59, 130, 246, 0.1);
        border-left: 4px solid #3b82f6;
    }
    
    .stSuccess {
        background-color: rgba(34, 197, 94, 0.1);
        border-left: 4px solid #22c55e;
    }
    
    .stWarning {
        background-color: rgba(251, 146, 60, 0.1);
        border-left: 4px solid #fb923c;
    }
    
    .stError {
        background-color: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'dataset_loaded' not in st.session_state:
    st.session_state.dataset_loaded = False
if 'preprocessed' not in st.session_state:
    st.session_state.preprocessed = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'anomaly_detector_trained' not in st.session_state:
    st.session_state.anomaly_detector_trained = False

# Header
st.title("🛰️ Hyperspectral Anomaly Detection & Classification Platform")
st.markdown("""<div style='background: rgba(30, 41, 59, 0.5); padding: 1rem; border-radius: 8px; border-left: 4px solid #dc2626;'>
    <p style='margin: 0; color: #e2e8f0;'>
        A comprehensive platform for hyperspectral image analysis using deep learning. 
        Perform classification with CNN+MLP architecture and detect anomalies using advanced algorithms.
    </p>
</div>""", unsafe_allow_html=True)

st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/satellite.png", width=80)
    st.title("⚙️ Configuration")
    
    # Workflow selector
    workflow = st.radio(
        "Select Workflow",
        ["📊 Data Loading", "🔧 Preprocessing", "🤖 Training", "📈 Inference", "🔍 Anomaly Detection"],
        index=0
    )
    
    st.markdown("---")
    
    # Model parameters
    with st.expander("🎯 Model Parameters", expanded=False):
        patch_size = st.slider("Patch Size", 3, 11, 5, step=2, help="Size of spatial window around each pixel")
        n_components = st.slider("PCA Components", 10, 50, 30, help="Number of principal components to retain")
        test_size = st.slider("Test Size", 0.1, 0.5, 0.3, step=0.05, help="Proportion of data for testing")
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001
        )
    
    with st.expander("🏋️ Training Parameters", expanded=False):
        epochs = st.slider("Max Epochs", 10, 200, 100, help="Maximum training epochs (early stopping applies)")
        batch_size = st.select_slider("Batch Size", options=[16, 32, 64, 128, 256], value=64)
    
    with st.expander("🔍 Anomaly Detection", expanded=False):
        anomaly_method = st.selectbox(
            "Detection Method",
            ["autoencoder", "ocsvm", "isolation_forest"],
            help="Method for anomaly detection"
        )
        contamination = st.slider(
            "Expected Contamination",
            0.01, 0.3, 0.1,
            help="Expected proportion of anomalies in dataset"
        )

# Main content area
if workflow == "📊 Data Loading":
    st.header("📊 Dataset Loading")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Choose Data Source")
        data_source = st.radio(
            "Select data source:",
            ["Pre-configured Datasets", "Upload Custom Dataset"],
            horizontal=True
        )
        
        if data_source == "Pre-configured Datasets":
            dataset_name = st.selectbox(
                "Select Dataset",
                list(DATASETS_CONFIG.keys()),
                help="Choose from available hyperspectral datasets"
            )
            
            if st.button("🚀 Load Dataset", type="primary", use_container_width=True):
                with st.spinner(f"Loading {dataset_name} dataset..."):
                    try:
                        loader = DatasetLoader()
                        img, gt = loader.load_dataset(dataset_name=dataset_name)
                        
                        st.session_state.img = img
                        st.session_state.gt = gt
                        st.session_state.dataset_loaded = True
                        st.session_state.dataset_name = dataset_name
                        
                        st.success(f"✅ {dataset_name} dataset loaded successfully!")
                    except Exception as e:
                        st.error(f"❌ Error loading dataset: {str(e)}")
        
        else:  # Upload custom dataset
            st.info("📁 Upload your hyperspectral image and ground truth as .mat files")
            
            col_a, col_b = st.columns(2)
            with col_a:
                img_file = st.file_uploader("Hyperspectral Image (.mat)", type=['mat'])
            with col_b:
                gt_file = st.file_uploader("Ground Truth (.mat)", type=['mat'])
            
            if img_file and gt_file and st.button("🚀 Load Custom Dataset", type="primary", use_container_width=True):
                with st.spinner("Loading custom dataset..."):
                    try:
                        # Save uploaded files temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.mat') as tmp_img:
                            tmp_img.write(img_file.read())
                            img_path = tmp_img.name
                        
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.mat') as tmp_gt:
                            tmp_gt.write(gt_file.read())
                            gt_path = tmp_gt.name
                        
                        loader = DatasetLoader()
                        img, gt = loader.load_dataset(img_path=img_path, gt_path=gt_path)
                        
                        st.session_state.img = img
                        st.session_state.gt = gt
                        st.session_state.dataset_loaded = True
                        st.session_state.dataset_name = "Custom Dataset"
                        
                        st.success("✅ Custom dataset loaded successfully!")
                    except Exception as e:
                        st.error(f"❌ Error loading dataset: {str(e)}")
    
    with col2:
        st.subheader("📋 Available Datasets")
        for name, config in DATASETS_CONFIG.items():
            with st.expander(f"📦 {name}"):
                st.write(f"**Image file:** {config['img']}")
                st.write(f"**Ground truth:** {config['gt']}")
    
    # Display dataset info if loaded
    if st.session_state.dataset_loaded:
        st.markdown("---")
        st.subheader("📊 Dataset Information")
        
        img = st.session_state.img
        gt = st.session_state.gt
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Image Shape", f"{img.shape[0]} × {img.shape[1]}")
        with col2:
            st.metric("Spectral Bands", img.shape[2])
        with col3:
            st.metric("Classes", len(np.unique(gt)) - 1)
        with col4:
            st.metric("Labeled Pixels", np.sum(gt > 0))
        
        # Visualize ground truth
        st.subheader("🗺️ Ground Truth Visualization")
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(gt, cmap='tab20')
        ax.set_title(f"{st.session_state.dataset_name} - Ground Truth", fontsize=14, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig)
        plt.close()

elif workflow == "🔧 Preprocessing":
    st.header("🔧 Data Preprocessing")
    
    if not st.session_state.dataset_loaded:
        st.warning("⚠️ Please load a dataset first!")
        st.stop()
    
    st.info("""Preprocessing pipeline includes:
    - **Normalization**: Standardize spectral bands
    - **PCA**: Reduce dimensionality while preserving information
    - **Patch Extraction**: Create spatial windows around pixels
    - **Train-Test Split**: Prepare data for training
    """)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if st.button("🔄 Run Preprocessing", type="primary", use_container_width=True):
            with st.spinner("Preprocessing data..."):
                try:
                    preprocessor = HyperspectralPreprocessor(
                        n_components=n_components,
                        patch_size=patch_size,
                        test_size=test_size
                    )
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Normalizing image...")
                    progress_bar.progress(25)
                    
                    result = preprocessor.preprocess_pipeline(
                        st.session_state.img,
                        st.session_state.gt
                    )
                    
                    status_text.text("Applying PCA...")
                    progress_bar.progress(50)
                    
                    status_text.text("Creating patches...")
                    progress_bar.progress(75)
                    
                    # Save to session state
                    st.session_state.preprocessor = preprocessor
                    st.session_state.X_train = result['X_train']
                    st.session_state.X_test = result['X_test']
                    st.session_state.y_train = result['y_train']
                    st.session_state.y_test = result['y_test']
                    st.session_state.img_pca = result['img_pca']
                    st.session_state.n_classes = result['n_classes']
                    st.session_state.preprocessed = True
                    
                    status_text.text("Complete!")
                    progress_bar.progress(100)
                    
                    st.success("✅ Preprocessing completed successfully!")
                    
                    # Show PCA variance plot
                    st.subheader("📊 PCA Explained Variance")
                    fig = plot_pca_variance(preprocessor.pca)
                    st.pyplot(fig)
                    plt.close()
                    
                except Exception as e:
                    st.error(f"❌ Error during preprocessing: {str(e)}")
    
    with col2:
        st.metric("Patch Size", f"{patch_size}×{patch_size}")
        st.metric("PCA Components", n_components)
        st.metric("Test Split", f"{int(test_size*100)}%")
    
    # Display preprocessing results
    if st.session_state.preprocessed:
        st.markdown("---")
        st.subheader("📈 Preprocessing Results")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Train Samples", len(st.session_state.X_train))
        with col2:
            st.metric("Test Samples", len(st.session_state.X_test))
        with col3:
            st.metric("Feature Shape", f"{patch_size}×{patch_size}×{n_components}")
        with col4:
            st.metric("Classes", st.session_state.n_classes)
        
        # Option to save preprocessed data
        if st.button("💾 Save Preprocessed Data"):
            output_dir = Path('./hyperspectral_app/outputs/preprocessed')
            save_preprocessed_data({
                'X_train': st.session_state.X_train,
                'X_test': st.session_state.X_test,
                'y_train': st.session_state.y_train,
                'y_test': st.session_state.y_test
            }, output_dir)
            st.success(f"✅ Data saved to {output_dir}")

elif workflow == "🤖 Training":
    st.header("🤖 Model Training")
    
    if not st.session_state.preprocessed:
        st.warning("⚠️ Please preprocess the dataset first!")
        st.stop()
    
    st.info("""**Model Architecture:**
    - CNN layers for spatial-spectral feature extraction
    - Batch normalization and dropout for regularization
    - MLP classifier for final classification
    - Dynamic learning rate scheduling and early stopping
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            with st.spinner("Training model..."):
                try:
                    # Build model
                    model = HyperspectralCNN(
                        patch_size=patch_size,
                        n_bands=n_components,
                        n_classes=st.session_state.n_classes,
                        learning_rate=learning_rate
                    )
                    model.build_model()
                    
                    # Display model summary
                    with st.expander("📋 Model Architecture"):
                        summary_str = []
                        model.model.summary(print_fn=lambda x: summary_str.append(x))
                        st.code('\n'.join(summary_str))
                    
                    # Create checkpoint path
                    checkpoint_dir = Path('./hyperspectral_app/models')
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_path = checkpoint_dir / 'best_model.h5'
                    
                    # Train model
                    progress_placeholder = st.empty()
                    progress_placeholder.info("🏋️ Training in progress...")
                    
                    history = model.train(
                        st.session_state.X_train,
                        st.session_state.y_train,
                        st.session_state.X_test,
                        st.session_state.y_test,
                        epochs=epochs,
                        batch_size=batch_size,
                        checkpoint_path=str(checkpoint_path)
                    )
                    
                    progress_placeholder.empty()
                    
                    # Save to session state
                    st.session_state.model = model
                    st.session_state.history = history
                    st.session_state.model_trained = True
                    
                    st.success("✅ Model training completed!")
                    
                    # Evaluate on test set
                    test_loss, test_acc = model.evaluate(
                        st.session_state.X_test,
                        st.session_state.y_test
                    )
                    
                    col_a, col_b = st.columns(2)
                    col_a.metric("Test Loss", f"{test_loss:.4f}")
                    col_b.metric("Test Accuracy", f"{test_acc*100:.2f}%")
                    
                    # Plot training history
                    st.subheader("📈 Training History")
                    fig = plot_training_history(history)
                    st.pyplot(fig)
                    plt.close()
                    
                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with col2:
        st.metric("Epochs", epochs)
        st.metric("Batch Size", batch_size)
        st.metric("Learning Rate", learning_rate)
    
    # Display training results if model is trained
    if st.session_state.model_trained:
        st.markdown("---")
        st.subheader("💾 Model Management")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save Model", use_container_width=True):
                save_path = Path('./hyperspectral_app/models/final_model.h5')
                st.session_state.model.save_model(str(save_path))
                st.success(f"✅ Model saved to {save_path}")
        
        with col2:
            if st.button("📊 Show Confusion Matrix", use_container_width=True):
                predictions = st.session_state.model.predict(st.session_state.X_test)
                y_pred = np.argmax(predictions, axis=1)
                
                fig = plot_confusion_matrix(
                    st.session_state.y_test,
                    y_pred
                )
                st.pyplot(fig)
                plt.close()

elif workflow == "📈 Inference":
    st.header("📈 Classification & Inference")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model first or load a pre-trained model!")
        
        # Option to load pre-trained model
        st.subheader("📂 Load Pre-trained Model")
        model_file = st.file_uploader("Upload Model (.h5)", type=['h5'])
        
        if model_file and st.button("Load Model"):
            with st.spinner("Loading model..."):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.h5') as tmp:
                        tmp.write(model_file.read())
                        model_path = tmp.name
                    
                    model = HyperspectralCNN(
                        patch_size=patch_size,
                        n_bands=n_components,
                        n_classes=st.session_state.n_classes,
                        learning_rate=learning_rate
                    )
                    model.load_model(model_path)
                    
                    st.session_state.model = model
                    st.session_state.model_trained = True
                    st.success("✅ Model loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading model: {str(e)}")
        st.stop()
    
    st.info("Generate classification maps for the entire hyperspectral image")
    
    if st.button("🎯 Generate Classification Map", type="primary", use_container_width=True):
        with st.spinner("Generating classification map..."):
            try:
                # Create patches for all pixels
                all_patches = st.session_state.preprocessor.create_all_patches(
                    st.session_state.img_pca
                )
                
                # Predict
                progress_bar = st.progress(0)
                predictions = st.session_state.model.predict(all_patches, batch_size=256)
                progress_bar.progress(100)
                
                # Get class labels
                class_predictions = np.argmax(predictions, axis=1)
                
                # Create classification map
                from utils import create_classification_map
                classification_map = create_classification_map(
                    class_predictions,
                    st.session_state.img.shape
                )
                
                st.session_state.classification_map = classification_map
                
                st.success("✅ Classification map generated!")
                
                # Display maps
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Ground Truth")
                    fig_gt = plot_classification_map(
                        st.session_state.gt,
                        title='Ground Truth'
                    )
                    st.pyplot(fig_gt)
                    plt.close()
                
                with col2:
                    st.subheader("Predicted Classification")
                    fig_pred = plot_classification_map(
                        classification_map,
                        title='Predicted Classification'
                    )
                    st.pyplot(fig_pred)
                    plt.close()
                
                # Calculate accuracy for labeled pixels
                gt_flat = st.session_state.gt.flatten()
                pred_flat = classification_map.flatten()
                
                # Only consider labeled pixels
                mask = gt_flat > 0
                accuracy = np.mean((gt_flat[mask] - 1) == pred_flat[mask])
                
                st.metric("Overall Accuracy (labeled pixels)", f"{accuracy*100:.2f}%")
                
            except Exception as e:
                st.error(f"❌ Error during inference: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

elif workflow == "🔍 Anomaly Detection":
    st.header("🔍 Anomaly Detection")
    
    if not st.session_state.preprocessed:
        st.warning("⚠️ Please preprocess the dataset first!")
        st.stop()
    
    st.info(f"""**Anomaly Detection Method: {anomaly_method.upper()}**
    
    Detect pixels that deviate significantly from normal patterns in the hyperspectral data.
    """)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if st.button("🔍 Train Anomaly Detector", type="primary", use_container_width=True):
            with st.spinner(f"Training {anomaly_method} anomaly detector..."):
                try:
                    detector = AnomalyDetector(
                        method=anomaly_method,
                        contamination=contamination
                    )
                    
                    # Use training data as "normal" samples
                    if anomaly_method == 'autoencoder':
                        detector.train(
                            st.session_state.X_train,
                            epochs=50,
                            batch_size=64
                        )
                    else:
                        detector.train(st.session_state.X_train)
                    
                    st.session_state.anomaly_detector = detector
                    st.session_state.anomaly_detector_trained = True
                    
                    st.success(f"✅ {anomaly_method.upper()} detector trained successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error training detector: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with col2:
        st.metric("Method", anomaly_method.upper())
        st.metric("Contamination", f"{contamination*100:.1f}%")
    
    # Detect anomalies if detector is trained
    if st.session_state.anomaly_detector_trained:
        st.markdown("---")
        st.subheader("🎯 Detect Anomalies")
        
        if st.button("🚀 Run Anomaly Detection", use_container_width=True):
            with st.spinner("Detecting anomalies..."):
                try:
                    # Create patches for all pixels
                    all_patches = st.session_state.preprocessor.create_all_patches(
                        st.session_state.img_pca
                    )
                    
                    # Detect anomalies
                    anomalies, scores = st.session_state.anomaly_detector.detect(all_patches)
                    
                    st.session_state.anomalies = anomalies
                    st.session_state.anomaly_scores = scores
                    
                    # Display results
                    st.success("✅ Anomaly detection completed!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(
                            "Anomalies Detected",
                            f"{np.sum(anomalies)} pixels"
                        )
                    with col2:
                        st.metric(
                            "Anomaly Rate",
                            f"{(np.sum(anomalies) / len(anomalies)) * 100:.2f}%"
                        )
                    
                    # Plot anomaly heatmap
                    st.subheader("🗺️ Anomaly Heatmap")
                    fig = plot_anomaly_heatmap(
                        scores,
                        st.session_state.img.shape,
                        title=f'Anomaly Detection - {anomaly_method.upper()}'
                    )
                    st.pyplot(fig)
                    plt.close()
                    
                    # Binary anomaly map
                    st.subheader("📍 Binary Anomaly Map")
                    anomaly_map = anomalies.reshape(st.session_state.img.shape[:2])
                    fig_binary, ax = plt.subplots(figsize=(10, 8))
                    im = ax.imshow(anomaly_map, cmap='RdYlGn_r')
                    ax.set_title('Anomaly Map (Red = Anomaly)', fontsize=14, fontweight='bold')
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    st.pyplot(fig_binary)
                    plt.close()
                    
                except Exception as e:
                    st.error(f"❌ Error during anomaly detection: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #94a3b8; padding: 1rem;'>
    <p>🛰️ Hyperspectral Analysis Platform | Powered by Deep Learning</p>
    <p style='font-size: 0.875rem;'>Built with Streamlit, TensorFlow & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
