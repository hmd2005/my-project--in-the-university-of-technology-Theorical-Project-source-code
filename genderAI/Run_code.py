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

# --- CS50 Required Custom Functions ---

def check_dataset_exists(path):
    """Check if the dataset directory exists."""
    return os.path.exists(path)

def get_model_name():
    """Return the exact model filename."""
    return "gender_model_fixed.h5"

def get_gender_label(prediction_value):
    """Return 'Male' or 'Female' based on model prediction."""
    if prediction_value > 0.5:
        return "Male"
    return "Female"

def build_model(img_size):
    """Build and return the AI model."""
    base_model = MobileNetV2(input_shape=(*img_size, 3), include_top=False, weights='imagenet')
    base_model.trainable = False  
    
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x) 
    output = layers.Dense(1, activation='sigmoid')(x)  
    
    model = models.Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model, base_model

# --- Main Function ---

def main():
    # 1. Configuration & Constants
    DATA_DIR = "dataset"
    IMG_SIZE = (350, 350)
    BATCH_SIZE = 32
    SEED = 42
    INITIAL_EPOCHS = 20
    FINE_TUNE_EPOCHS = 20
    MODEL_PATH = get_model_name()

    print("\n--- Setting up Data Generators ---")

    # 2. Data Augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input, 
        rotation_range=30,          
        width_shift_range=0.2,      
        height_shift_range=0.2,     
        shear_range=0.2,            
        zoom_range=0.2,             
        horizontal_flip=True,       
        fill_mode='nearest',        
        validation_split=0.2        
    )

    train_generator = None
    val_generator = None
    class_weights = None

    # 3. Loading Data
    if check_dataset_exists(DATA_DIR):
        try:
            train_generator = train_datagen.flow_from_directory(
                DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
                class_mode='binary', subset='training', seed=SEED
            )
            val_generator = train_datagen.flow_from_directory(
                DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
                class_mode='binary', subset='validation', shuffle=False, seed=SEED
            )
            
            counter = Counter(train_generator.classes)
            total_samples = sum(counter.values())
            if len(counter) > 0:
                class_weights = {k: total_samples / (len(counter) * v) for k, v in counter.items()}
                
        except Exception as e:
            print(f"Warning: Issue loading dataset: {e}")
    else:
        print(f"Warning: '{DATA_DIR}' folder not found. Skipping training.")

    # 4. Initialize Model
    model, base_model = build_model(IMG_SIZE)

    # 5. Training Process
    if train_generator:
        print("\n--- Starting Training Process ---")
        callbacks = [
            ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
        ]

        model.fit(train_generator, validation_data=val_generator, epochs=INITIAL_EPOCHS,
                  class_weight=class_weights, callbacks=callbacks)

        base_model.trainable = True
        for layer in base_model.layers[:-50]:
            layer.trainable = False
            
        model.compile(optimizer=optimizers.Adam(learning_rate=1e-5),
                      loss='binary_crossentropy', metrics=['accuracy'])
                      
        model.fit(train_generator, validation_data=val_generator,
                  epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS, initial_epoch=INITIAL_EPOCHS,
                  class_weight=class_weights, callbacks=callbacks)
        
        model.save(MODEL_PATH)
        final_model = model
    else:
        if check_dataset_exists(MODEL_PATH):
            final_model = tf.keras.models.load_model(MODEL_PATH)
        else:
            final_model = model

    # 6. Real-time Inference (Webcam)
    print("\n--- Starting Live Detection (Press 'q' to exit) ---")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        frame = cv2.resize(frame, (1280, 720))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        
        for (x, y, w, h) in faces:
            offset = 20
            x_new = max(0, x - offset)
            y_new = max(0, y - offset)
            w_new = min(frame.shape[1] - x_new, w + offset * 2)
            h_new = min(frame.shape[0] - y_new, h + offset * 2)
            
            face_roi = frame[y_new:y_new + h_new, x_new:x_new + w_new]
            
            if face_roi.size > 0:
                try:
                    roi_resized = cv2.resize(face_roi, IMG_SIZE)
                    roi_array = tf.keras.preprocessing.image.img_to_array(roi_resized)
                    roi_array = np.expand_dims(roi_array, axis=0)
                    roi_processed = preprocess_input(roi_array)
                    
                    prediction = final_model.predict(roi_processed, verbose=0)[0][0]
                    
                    label = get_gender_label(prediction)
                    
                    if label == "Male":
                        color = (0, 255, 0)
                        confidence = prediction
                    else:
                        color = (0, 0, 255)
                        confidence = 1 - prediction
                        
                    label_text = f"{label} ({confidence * 100:.1f}%)"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 4)
                    cv2.putText(frame, label_text, (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                except Exception:
                    pass
                    
        cv2.imshow("Gender Detection System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
