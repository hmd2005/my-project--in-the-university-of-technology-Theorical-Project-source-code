import os
import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
 
# =========================================================================
# 1. CONFIGURATION
# =========================================================================
DATA_DIR = "dataset"            # Folder containing 'Male' and 'Female' subfolders
IMG_SIZE = (350, 350)           # Input size for MobileNetV2
BATCH_SIZE = 32
SEED = 42
INITIAL_EPOCHS = 20
FINE_TUNE_EPOCHS = 20
MODEL_PATH = "gender_model_fixed.h5"
 
# --- Bias / threshold control ---
# If the model keeps predicting "Female" for a face that is actually "Male",
# it usually means one of two things:
#   (1) the training data is imbalanced or does not contain enough images
#       similar to your own face/lighting/angle -> the real fix is adding
#       more "Male" training images that look like you and retraining.
#   (2) the decision boundary of 0.5 is simply not well centered for your
#       camera/lighting. As a quick, non-retraining fix, you can shift the
#       threshold below 0.5 so borderline cases lean towards "Male".
# Try values like 0.5 -> 0.42 -> 0.35 and see what works best for your face.
GENDER_THRESHOLD = 0.40
 
# --- Smoothing control (keeps the % from jumping every frame) ---
# We keep the last N raw predictions and average them (a simple moving
# average). Higher SMOOTHING_WINDOW = more stable but slower to react to
# an actual change of person in front of the camera.
SMOOTHING_WINDOW = 20            # number of frames to average over
RESET_AFTER_MISSING_FRAMES = 10  # if no face seen for this many frames, clear history
 
print("\n--- Setting up Data Generators ---")
 
# =========================================================================
# 2. DATA AUGMENTATION
# =========================================================================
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
 
# =========================================================================
# 3. LOADING DATA
# =========================================================================
if os.path.exists(DATA_DIR):
    try:
        train_generator = train_datagen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='training',
            seed=SEED
        )
 
        val_generator = train_datagen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='validation',
            shuffle=False,
            seed=SEED
        )
 
        # IMPORTANT: check this printed mapping. Keras assigns labels
        # alphabetically, so it is usually {'Female': 0, 'Male': 1}.
        # If your folders are named differently, the mapping (and therefore
        # which side of 0.5 means "Male") can flip. Always verify this line.
        print("Class Mapping:", train_generator.class_indices)
 
        counter = Counter(train_generator.classes)
        total_samples = sum(counter.values())
        if len(counter) > 0:
            class_weights = {k: total_samples / (len(counter) * v) for k, v in counter.items()}
            print("Class Weights calculated:", class_weights)
            print("Images per class:", dict(counter))
            # If one class has far fewer images than the other, that
            # imbalance is very likely the real cause of the bias you see.
 
    except Exception as e:
        print(f"Warning: Issue loading dataset: {e}")
else:
    print(f"Warning: '{DATA_DIR}' folder not found. Skipping training.")
 
# =========================================================================
# 4. MODEL ARCHITECTURE
# =========================================================================
def build_model():
    base_model = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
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
 
model, base_model = build_model()
 
# =========================================================================
# 5. TRAINING
# =========================================================================
if train_generator:
    print("\n--- Starting Training Process ---")
 
    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
    ]
 
    print("Phase 1: Training Top Layers...")
    history_1 = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )
 
    print("Phase 2: Fine-tuning MobileNet Layers...")
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False
 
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
    if os.path.exists(MODEL_PATH):
        print(f"Loading pre-trained model from {MODEL_PATH}...")
        final_model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print("No dataset and no saved model found. Using untrained model (Results will be random).")
        final_model = model
 
# =========================================================================
# 6. REAL-TIME INFERENCE (WEBCAM) WITH SMOOTHING
# =========================================================================
print("\n--- Starting Live Detection (Press 'q' to exit) ---")
 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
 
if not cap.isOpened():
    print("Error: Could not open camera.")
 
# History of raw predictions used for the moving average (stabilizes the %)
prediction_history = deque(maxlen=SMOOTHING_WINDOW)
frames_without_face = 0
 
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
 
    frame = cv2.resize(frame, (1280, 720))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
 
    if len(faces) == 0:
        frames_without_face += 1
        # Clear the smoothing history if the face has been gone for a while,
        # so the % doesn't "carry over" from a previous person.
        if frames_without_face > RESET_AFTER_MISSING_FRAMES:
            prediction_history.clear()
    else:
        frames_without_face = 0
 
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
 
                raw_prediction = final_model.predict(roi_processed, verbose=0)[0][0]
 
                # --- Smoothing: add this frame's raw score to history, then
                # use the AVERAGE of recent frames instead of the single
                # noisy frame. This is what keeps the on-screen % stable. ---
                prediction_history.append(raw_prediction)
                smoothed_prediction = float(np.mean(prediction_history))
 
                if smoothed_prediction > GENDER_THRESHOLD:
                    label = "Male"
                    color = (0, 255, 0)
                    confidence = smoothed_prediction
                else:
                    label = "Female"
                    color = (0, 0, 255)
                    confidence = 1 - smoothed_prediction
 
                label_text = f"{label} ({confidence * 100:.1f}%)"
 
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 4)
                cv2.putText(frame, label_text, (x, y - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            except Exception as e:
                pass
 
    cv2.imshow("Gender Detection System", frame)
 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
 
cap.release()
cv2.destroyAllWindows()
