import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np

class HyperspectralCNN:
    def __init__(self, patch_size, n_bands, n_classes, learning_rate=0.001):
        self.patch_size = patch_size
        self.n_bands = n_bands
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
    
    def build_model(self):
        """Build CNN + MLP architecture for hyperspectral classification"""
        inputs = keras.Input(shape=(self.patch_size, self.patch_size, self.n_bands))
        
        # CNN layers for spatial-spectral feature extraction
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        # MLP classifier
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.4)(x)
        
        outputs = layers.Dense(self.n_classes, activation='softmax')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='hyperspectral_cnn')
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def get_callbacks(self, checkpoint_path):
        """Get training callbacks"""
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        checkpoint = ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        return [early_stopping, reduce_lr, checkpoint]
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=64, checkpoint_path='best_model.h5'):
        """Train the model"""
        if self.model is None:
            self.build_model()
        
        callbacks = self.get_callbacks(checkpoint_path)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X, batch_size=256):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        return self.model.predict(X, batch_size=batch_size, verbose=0)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test data"""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        return self.model.evaluate(X_test, y_test, verbose=0)
    
    def save_model(self, filepath):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """Load model from disk"""
        self.model = keras.models.load_model(filepath)
        return self.model
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            self.build_model()
        return self.model.summary()
