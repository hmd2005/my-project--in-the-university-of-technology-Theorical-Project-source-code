import os
import cv2
import numpy as np
import tensorflow as tf 
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models, optimizers 
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from collections import Counter

# --- 1. Configuration & Constants ---
# Define paths and settings for the model
DATA_DIR = "dataset"            # Folder containing 'Male' and 'Female' subfolders
IMG_SIZE = (350, 350)           # Input size for MobileNetV2
BATCH_SIZE = 32                 # Number of images to process at once
SEED = 42                       # Seed for reproducibility
INITIAL_EPOCHS = 15              # Epochs for training the head
FINE_TUNE_EPOCHS = 15            # Epochs for fine-tuning the base model
MODEL_PATH = "gender_model_fixed.h5" # Filename to save the best model

print("\n--- Setting up Data Generators ---")

# --- 2. Data Augmentation ---
# Create an image generator that augments data to prevent overfitting
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input, # Normalize pixel values to [-1, 1]
    rotation_range=20,          # Rotate images randomly by 20 degrees
    width_shift_range=0.1,      # Shift width by 10%
    height_shift_range=0.1,     # Shift height by 10%
    shear_range=0.1,            # Apply shear transformation
    zoom_range=0.1,             # Zoom in/out by 10%
    horizontal_flip=True,       # Flip images horizontally
    fill_mode='nearest',        # Fill empty pixels after rotation
    validation_split=0.2        # Reserve 20% of data for validation
)

train_generator = None
val_generator = None
class_weights = None

# --- 3. Loading Data ---
if os.path.exists(DATA_DIR):
    try:
        # Load Training Data
        train_generator = train_datagen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',    # Binary labels (0 or 1)
            subset='training',      # Select training subset
            seed=SEED
        )
        
        # Load Validation Data
        val_generator = train_datagen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='validation',    # Select validation subset
            shuffle=False,          # Don't shuffle validation data
            seed=SEED
        )
        
        print("Class Mapping:", train_generator.class_indices)
        
        # Calculate Class Weights to handle data imbalance
        counter = Counter(train_generator.classes)
        total_samples = sum(counter.values())
        if len(counter) > 0:
            class_weights = {k: total_samples / (len(counter) * v) for k, v in counter.items()}
            print("Class Weights calculated:", class_weights)
            
    except Exception as e:
        print(f"Warning: Issue loading dataset: {e}")
else:
    print(f"Warning: '{DATA_DIR}' folder not found. Skipping training.")

# --- 4. Model Architecture ---
def build_model():
    # Load MobileNetV2 as the base model (Feature Extractor)
    # include_top=False removes the original classification layer
    base_model = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
    base_model.trainable = False  # Freeze base model weights initially
    
    # Add custom classification head
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x) # Dropout to reduce overfitting
    output = layers.Dense(1, activation='sigmoid')(x)  # Sigmoid for binary output (0 or 1)
    
    # Compile the model
    model = models.Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model, base_model

model, base_model = build_model()

# --- 5. Training Process ---
if train_generator:
    print("\n--- Starting Training Process ---")
    
    # Define Callbacks for training optimization
    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ]

    # Phase 1: Train only the top layers (Head)
    print("Phase 1: Training Top Layers...")
    history_1 = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # Phase 2: Fine-tuning (Unfreeze top layers of MobileNet)
    print("Phase 2: Fine-tuning MobileNet Layers...")
    base_model.trainable = True
    
    # Freeze the bottom layers, keep only the top 40 layers trainable
    for layer in base_model.layers[:-40]:
        layer.trainable = False
        
    # Recompile with a very low learning rate for fine-tuning
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-5),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
                  
    history_2 = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
        initial_epoch=INITIAL_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    print(f"Training Complete. Model saved to {MODEL_PATH}")
    model.save(MODEL_PATH)
    final_model = model
else:
    # Use pre-trained model if dataset is missing
    if os.path.exists(MODEL_PATH):
        print(f"Loading pre-trained model from {MODEL_PATH}...")
        final_model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print("No dataset and no saved model found. Using untrained model (Results will be random).")
        final_model = model

# --- 6. Real-time Inference (Webcam) ---
print("\n--- Starting Live Detection (Press 'q' to exit) ---")

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0) # Open default camera

if not cap.isOpened():
    print("Error: Could not open camera.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
        
    # Convert frame to Grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    for (x, y, w, h) in faces:
        # Add a small offset/padding around the face
        offset = 20
        x_new = max(0, x - offset)
        y_new = max(0, y - offset)
        w_new = min(frame.shape[1] - x_new, w + offset * 2)
        h_new = min(frame.shape[0] - y_new, h + offset * 2)
        
        # Crop the face region (Region of Interest)
        face_roi = frame[y_new:y_new + h_new, x_new:x_new + w_new]
        
        if face_roi.size > 0:
            try:
                # Preprocess the face for the model
                roi_resized = cv2.resize(face_roi, IMG_SIZE)
                roi_array = tf.keras.preprocessing.image.img_to_array(roi_resized)
                roi_array = np.expand_dims(roi_array, axis=0) # Add batch dimension
                roi_processed = preprocess_input(roi_array)
                
                # Predict Gender
                prediction = final_model.predict(roi_processed, verbose=0)[0][0]
                
                # Interpret Prediction
                if prediction > 0.5:
                    label = "Male"
                    color = (0, 255, 0)   # Green for Male
                    confidence = prediction
                else:
                    label = "Female"
                    color = (0, 0, 255)   # Red for Female
                    confidence = 1 - prediction
                    
                label_text = f"{label} ({confidence * 100:.1f}%)"
                
                # Draw rectangle and label on the frame
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label_text, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            except Exception as e:
                pass
                
    # Display the resulting frame
    cv2.imshow("Gender Detection System", frame)
    
    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()