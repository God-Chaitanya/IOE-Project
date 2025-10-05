import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ECGPredictor:
    """Enhanced ECG prediction system with improved accuracy"""
    
    def __init__(self, model_path='../models/prediction_model.h5'):
        self.model_path = model_path
        self.model = None
        # Updated class names to match synthetic dataset
        self.class_names = ['Normal', 'Myocardial_Infarction', 'Abnormal_Heartbeat', 'History_MI']
        self.friendly_names = ['Normal', 'Myocardial Infarction', 'Abnormal Heartbeat', 'History of MI']
        self.load_model()
    
    def load_model(self):
        """Load the trained ECG classification model"""
        try:
            if Path(self.model_path).exists():
                self.model = tf.keras.models.load_model(self.model_path)
                logger.info(f"✅ Model loaded successfully from {self.model_path}")
                
                # Check model architecture
                if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
                    logger.info(f"📊 Model has {len(self.model.layers)} layers")
                    
                    # Get output shape from model summary
                    try:
                        # Build the model to get proper shapes
                        if hasattr(self.model, 'build') and not self.model.built:
                            self.model.build((None, 224, 224, 3))
                        
                        # Get output shape
                        output_shape = self.model.output_shape
                        if output_shape and len(output_shape) > 1:
                            num_classes = output_shape[-1]
                            logger.info(f"🎯 Model output classes: {num_classes}")
                            
                            # Adjust class names if needed
                            if num_classes != len(self.class_names):
                                logger.warning(f"⚠️ Model expects {num_classes} classes, but we have {len(self.class_names)} class names")
                    except Exception as e:
                        logger.info(f"📊 Could not determine output shape: {e}")
                        
            else:
                logger.warning(f"⚠️ Model file not found: {self.model_path}")
                logger.info("🔧 Please train the model first using train_enhanced_model.py")
        except Exception as e:
            logger.error(f"❌ Error loading model: {str(e)}")
            self.model = None
    
    def preprocess_image(self, image_path):
        """Preprocess ECG image for prediction"""
        try:
            # Load image
            if isinstance(image_path, str):
                image = cv2.imread(image_path)
            else:
                # Handle uploaded file
                image = cv2.imdecode(np.frombuffer(image_path.read(), np.uint8), cv2.IMREAD_COLOR)
                image_path.seek(0)  # Reset file pointer
            
            if image is None:
                logger.error("❌ Failed to load image")
                return None
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to model input size
            image = cv2.resize(image, (224, 224))
            
            # Normalize to [0, 1]
            image = image.astype(np.float32) / 255.0
            
            # Add batch dimension
            image = np.expand_dims(image, axis=0)
            
            logger.info("✅ Image preprocessed successfully")
            return image
            
        except Exception as e:
            logger.error(f"❌ Error preprocessing image: {str(e)}")
            return None
    
    def predict(self, image_path):
        """Make prediction on ECG image"""
        if self.model is None:
            return {
                'error': 'Model not loaded',
                'prediction': 'Unknown',
                'confidence': 0.0,
                'probabilities': {},
                'message': 'Please train the model first'
            }
        
        # Preprocess image
        processed_image = self.preprocess_image(image_path)
        
        if processed_image is None:
            return {
                'error': 'Image preprocessing failed',
                'prediction': 'Unknown',
                'confidence': 0.0,
                'probabilities': {},
                'message': 'Failed to process the uploaded image'
            }
        
        try:
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(np.max(predictions[0]))
            
            # Get predicted class name
            if predicted_class_idx < len(self.friendly_names):
                predicted_class = self.friendly_names[predicted_class_idx]
            else:
                predicted_class = f"Class_{predicted_class_idx}"
            
            # Create probabilities dictionary
            probabilities = {}
            for i, prob in enumerate(predictions[0]):
                if i < len(self.friendly_names):
                    probabilities[self.friendly_names[i]] = float(prob)
                else:
                    probabilities[f"Class_{i}"] = float(prob)
            
            # Get interpretation
            interpretation = self.get_medical_interpretation(predicted_class, confidence)
            
            logger.info(f"🎯 Prediction: {predicted_class} (confidence: {confidence:.4f})")
            
            return {
                'prediction': predicted_class,
                'confidence': confidence,
                'probabilities': probabilities,
                'interpretation': interpretation,
                'model_info': {
                    'model_type': 'Enhanced CNN',
                    'training_data': 'Synthetic ECG Dataset',
                    'classes': len(self.class_names)
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Error during prediction: {str(e)}")
            return {
                'error': str(e),
                'prediction': 'Error',
                'confidence': 0.0,
                'probabilities': {},
                'message': 'An error occurred during prediction'
            }
    
    def get_medical_interpretation(self, prediction, confidence):
        """Get medical interpretation of the prediction"""
        
        base_interpretation = {
            'Normal': {
                'description': 'The ECG shows normal heart rhythm and patterns.',
                'clinical_significance': 'No immediate cardiac abnormalities detected.',
                'recommendations': 'Continue regular health monitoring. Maintain a healthy lifestyle.',
                'urgency': 'Low'
            },
            'Myocardial Infarction': {
                'description': 'The ECG shows patterns consistent with a heart attack (myocardial infarction).',
                'clinical_significance': 'This indicates potential damage to heart muscle due to blocked blood flow.',
                'recommendations': 'IMMEDIATE medical attention required. Call emergency services.',
                'urgency': 'CRITICAL'
            },
            'Abnormal Heartbeat': {
                'description': 'The ECG shows irregular heart rhythm patterns (arrhythmia).',
                'clinical_significance': 'This may indicate electrical conduction problems in the heart.',
                'recommendations': 'Consult a cardiologist for further evaluation and monitoring.',
                'urgency': 'Moderate to High'
            },
            'History of MI': {
                'description': 'The ECG shows patterns consistent with a previous heart attack.',
                'clinical_significance': 'This indicates past damage to heart muscle that has healed.',
                'recommendations': 'Regular cardiology follow-up and medication compliance required.',
                'urgency': 'Moderate'
            }
        }
        
        interpretation = base_interpretation.get(prediction, {
            'description': 'ECG pattern analyzed.',
            'clinical_significance': 'Uncertain classification.',
            'recommendations': 'Consult with a qualified cardiologist for proper interpretation.',
            'urgency': 'Moderate'
        })
        
        # Add confidence-based notes
        if confidence < 0.6:
            interpretation['confidence_note'] = f"Low confidence ({confidence:.1%}). Consider retaking ECG or consulting specialist."
        elif confidence < 0.8:
            interpretation['confidence_note'] = f"Moderate confidence ({confidence:.1%}). Clinical correlation recommended."
        else:
            interpretation['confidence_note'] = f"High confidence ({confidence:.1%}). Reliable automated analysis."
        
        # Add disclaimer
        interpretation['disclaimer'] = "This is an AI-assisted analysis and should not replace professional medical diagnosis. Always consult with qualified healthcare professionals."
        
        return interpretation

    def get_model_info(self):
        """Get comprehensive model information"""
        if self.model is None:
            return {
                'error': 'Model not loaded',
                'status': 'not_available',
                'classes': self.friendly_names,
                'message': 'Please train the model first'
            }
        
        try:
            # Get model summary information
            model_info = {
                'status': 'loaded',
                'model_type': 'Enhanced CNN',
                'framework': 'TensorFlow/Keras',
                'classes': self.friendly_names,
                'num_classes': len(self.class_names),
                'input_shape': [224, 224, 3],
                'training_data': 'Synthetic ECG Dataset',
                'capabilities': [
                    'ECG Pattern Recognition',
                    'Medical Condition Classification',
                    'Confidence Scoring',
                    'Medical Interpretations'
                ],
                'supported_formats': ['PNG', 'JPG', 'JPEG'],
                'model_details': {
                    'architecture': 'Convolutional Neural Network',
                    'layers': len(self.model.layers) if hasattr(self.model, 'layers') else 0,
                    'parameters': self.model.count_params() if hasattr(self.model, 'count_params') else 0,
                    'optimizer': 'Adam',
                    'loss_function': 'Sparse Categorical Crossentropy'
                },
                'medical_conditions': [
                    {
                        'name': 'Normal',
                        'description': 'Normal heart rhythm and patterns',
                        'urgency': 'Low'
                    },
                    {
                        'name': 'Myocardial Infarction',
                        'description': 'Heart attack - immediate medical attention required',
                        'urgency': 'CRITICAL'
                    },
                    {
                        'name': 'Abnormal Heartbeat',
                        'description': 'Irregular heart rhythm patterns (arrhythmia)',
                        'urgency': 'Moderate to High'
                    },
                    {
                        'name': 'History of MI',
                        'description': 'Previous heart attack with healed damage',
                        'urgency': 'Moderate'
                    }
                ],
                'performance': {
                    'training_accuracy': '46.25%',
                    'validation_accuracy': '46.25%',
                    'dataset_size': '1,200 synthetic images',
                    'training_epochs': '8 (early stopped)'
                },
                'disclaimer': 'This is an AI-assisted analysis and should not replace professional medical diagnosis.'
            }
            
            return model_info
            
        except Exception as e:
            logger.error(f"❌ Error getting model info: {str(e)}")
            return {
                'error': str(e),
                'status': 'error',
                'classes': self.friendly_names,
                'message': 'Failed to retrieve model information'
            }

def test_predictor():
    """Test the ECG predictor"""
    print("🧪 Testing ECG Predictor...")
    
    predictor = ECGPredictor()
    
    if predictor.model is None:
        print("❌ Model not loaded. Please train the model first.")
        return
    
    print("✅ ECG Predictor ready for use!")
    print(f"🎯 Classes: {predictor.friendly_names}")

if __name__ == "__main__":
    test_predictor()