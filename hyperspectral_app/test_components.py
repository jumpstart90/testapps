#!/usr/bin/env python3
"""
Test script to verify all components of the hyperspectral platform
"""

import sys
from pathlib import Path
import numpy as np

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    try:
        from data_loader import DatasetLoader, DATASETS_CONFIG
        from preprocessing import HyperspectralPreprocessor
        from model import HyperspectralCNN
        from anomaly_detector import AnomalyDetector
        from utils import (
            plot_training_history,
            plot_classification_map,
            plot_anomaly_heatmap,
            plot_pca_variance
        )
        print("✓ All imports successful")
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        return False

def test_data_loader():
    """Test data loader functionality"""
    print("\\nTesting data loader...")
    try:
        from data_loader import DatasetLoader, DATASETS_CONFIG
        
        loader = DatasetLoader()
        available = loader.get_available_datasets()
        
        assert len(available) == 5, "Should have 5 datasets"
        assert 'IndianPines' in available, "IndianPines should be available"
        
        print(f"✓ Data loader works. Available datasets: {available}")
        return True
    except Exception as e:
        print(f"✗ Data loader error: {e}")
        return False

def test_preprocessor():
    """Test preprocessor with synthetic data"""
    print("\\nTesting preprocessor...")
    try:
        from preprocessing import HyperspectralPreprocessor
        
        # Create synthetic data
        img = np.random.rand(50, 50, 100)  # Small synthetic image
        gt = np.random.randint(0, 5, (50, 50))  # 4 classes + background
        gt[0:10, 0:10] = 0  # Add some background
        
        preprocessor = HyperspectralPreprocessor(
            n_components=10,
            patch_size=5,
            test_size=0.3
        )
        
        result = preprocessor.preprocess_pipeline(img, gt)
        
        assert 'X_train' in result, "Should have X_train"
        assert 'X_test' in result, "Should have X_test"
        assert result['X_train'].shape[-1] == 10, "Should have 10 PCA components"
        
        print(f"✓ Preprocessor works")
        print(f"  Train samples: {len(result['X_train'])}")
        print(f"  Test samples: {len(result['X_test'])}")
        print(f"  Number of classes: {result['n_classes']}")
        return True
    except Exception as e:
        print(f"✗ Preprocessor error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model():
    """Test model building"""
    print("\\nTesting model...")
    try:
        from model import HyperspectralCNN
        
        model = HyperspectralCNN(
            patch_size=5,
            n_bands=10,
            n_classes=4,
            learning_rate=0.001
        )
        
        model.build_model()
        
        assert model.model is not None, "Model should be built"
        
        # Test with synthetic data
        X = np.random.rand(10, 5, 5, 10)
        predictions = model.predict(X)
        
        assert predictions.shape == (10, 4), "Should predict 4 classes for 10 samples"
        
        print("✓ Model works")
        print(f"  Model has {model.model.count_params():,} parameters")
        return True
    except Exception as e:
        print(f"✗ Model error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_anomaly_detector():
    """Test anomaly detector"""
    print("\\nTesting anomaly detector...")
    try:
        from anomaly_detector import AnomalyDetector
        
        # Test with synthetic data
        X_train = np.random.rand(100, 5, 5, 10)
        X_test = np.random.rand(20, 5, 5, 10)
        
        # Test autoencoder
        detector = AnomalyDetector(method='autoencoder', contamination=0.1)
        detector.train(X_train, epochs=2, batch_size=32)
        anomalies, scores = detector.detect(X_test)
        
        assert len(anomalies) == 20, "Should detect for 20 samples"
        assert len(scores) == 20, "Should have 20 scores"
        
        print("✓ Anomaly detector (autoencoder) works")
        print(f"  Detected {np.sum(anomalies)} anomalies out of {len(anomalies)}")
        
        # Test OCSVM
        detector_ocsvm = AnomalyDetector(method='ocsvm', contamination=0.1)
        detector_ocsvm.train(X_train)
        anomalies_ocsvm, scores_ocsvm = detector_ocsvm.detect(X_test)
        
        print("✓ Anomaly detector (ocsvm) works")
        
        return True
    except Exception as e:
        print(f"✗ Anomaly detector error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_streamlit_running():
    """Test if Streamlit app is running"""
    print("\\nTesting Streamlit app...")
    try:
        import subprocess
        result = subprocess.run(
            ['sudo', 'supervisorctl', 'status', 'streamlit'],
            capture_output=True,
            text=True
        )
        
        if 'RUNNING' in result.stdout:
            print("✓ Streamlit app is running")
            print("  Access at: http://localhost:8502")
            return True
        else:
            print("✗ Streamlit app is not running")
            print(result.stdout)
            return False
    except Exception as e:
        print(f"✗ Streamlit check error: {e}")
        return False

def main():
    print("="*80)
    print("🧪 HYPERSPECTRAL PLATFORM - COMPONENT TESTS")
    print("="*80)
    
    tests = [
        ("Imports", test_imports),
        ("Data Loader", test_data_loader),
        ("Preprocessor", test_preprocessor),
        ("Model", test_model),
        ("Anomaly Detector", test_anomaly_detector),
        ("Streamlit App", test_streamlit_running),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\\n✗ {name} test failed with exception: {e}")
            results.append((name, False))
    
    print("\\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:<10} {name}")
    
    print("="*80)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\\n🎉 All tests passed! Platform is ready to use.")
        return 0
    else:
        print("\\n⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
