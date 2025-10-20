import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf

class AnomalyDetector:
    def __init__(self, method='autoencoder', contamination=0.1):
        """
        method: 'autoencoder', 'ocsvm', or 'isolation_forest'
        contamination: expected proportion of anomalies
        """
        self.method = method
        self.contamination = contamination
        self.detector = None
        self.threshold = None
    
    def build_autoencoder(self, input_shape):
        """Build autoencoder for anomaly detection"""
        # Encoder
        encoder_input = keras.Input(shape=input_shape)
        x = layers.Flatten()(encoder_input)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dense(128, activation='relu')(x)
        encoded = layers.Dense(64, activation='relu')(x)
        
        # Decoder
        x = layers.Dense(128, activation='relu')(encoded)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dense(np.prod(input_shape), activation='sigmoid')(x)
        decoded = layers.Reshape(input_shape)(x)
        
        autoencoder = keras.Model(encoder_input, decoded, name='autoencoder')
        autoencoder.compile(optimizer='adam', loss='mse')
        
        self.detector = autoencoder
        return autoencoder
    
    def train_autoencoder(self, X_normal, epochs=50, batch_size=64, validation_split=0.2):
        """Train autoencoder on normal samples"""
        if self.detector is None:
            self.build_autoencoder(X_normal.shape[1:])
        
        history = self.detector.fit(
            X_normal, X_normal,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )
        
        # Calculate threshold based on reconstruction error
        reconstructions = self.detector.predict(X_normal, verbose=0)
        mse = np.mean(np.square(X_normal - reconstructions), axis=(1, 2, 3))
        self.threshold = np.percentile(mse, 95)  # 95th percentile as threshold
        
        return history
    
    def train_ocsvm(self, X_normal):
        """Train One-Class SVM"""
        # Flatten patches for OCSVM
        X_flat = X_normal.reshape(X_normal.shape[0], -1)
        
        self.detector = OneClassSVM(
            kernel='rbf',
            gamma='auto',
            nu=self.contamination
        )
        self.detector.fit(X_flat)
    
    def train_isolation_forest(self, X_normal):
        """Train Isolation Forest"""
        X_flat = X_normal.reshape(X_normal.shape[0], -1)
        
        self.detector = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1
        )
        self.detector.fit(X_flat)
    
    def train(self, X_normal, **kwargs):
        """Train anomaly detector based on selected method"""
        if self.method == 'autoencoder':
            return self.train_autoencoder(X_normal, **kwargs)
        elif self.method == 'ocsvm':
            return self.train_ocsvm(X_normal)
        elif self.method == 'isolation_forest':
            return self.train_isolation_forest(X_normal)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def detect_anomalies_autoencoder(self, X):
        """Detect anomalies using autoencoder"""
        reconstructions = self.detector.predict(X, verbose=0)
        mse = np.mean(np.square(X - reconstructions), axis=(1, 2, 3))
        
        # Return anomaly scores and binary predictions
        anomalies = (mse > self.threshold).astype(int)
        return anomalies, mse
    
    def detect_anomalies_ocsvm(self, X):
        """Detect anomalies using One-Class SVM"""
        X_flat = X.reshape(X.shape[0], -1)
        predictions = self.detector.predict(X_flat)
        
        # OCSVM returns -1 for anomalies, 1 for normal
        anomalies = (predictions == -1).astype(int)
        scores = self.detector.decision_function(X_flat)
        
        return anomalies, scores
    
    def detect_anomalies_isolation_forest(self, X):
        """Detect anomalies using Isolation Forest"""
        X_flat = X.reshape(X.shape[0], -1)
        predictions = self.detector.predict(X_flat)
        
        # Isolation Forest returns -1 for anomalies, 1 for normal
        anomalies = (predictions == -1).astype(int)
        scores = self.detector.decision_function(X_flat)
        
        return anomalies, scores
    
    def detect(self, X):
        """Detect anomalies based on selected method"""
        if self.detector is None:
            raise ValueError("Detector not trained yet")
        
        if self.method == 'autoencoder':
            return self.detect_anomalies_autoencoder(X)
        elif self.method == 'ocsvm':
            return self.detect_anomalies_ocsvm(X)
        elif self.method == 'isolation_forest':
            return self.detect_anomalies_isolation_forest(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def save(self, filepath):
        """Save detector to disk"""
        if self.method == 'autoencoder':
            self.detector.save(filepath)
        else:
            import joblib
            joblib.dump({'detector': self.detector, 'threshold': self.threshold}, filepath)
    
    def load(self, filepath):
        """Load detector from disk"""
        if self.method == 'autoencoder':
            self.detector = keras.models.load_model(filepath)
        else:
            import joblib
            data = joblib.load(filepath)
            self.detector = data['detector']
            self.threshold = data.get('threshold')
