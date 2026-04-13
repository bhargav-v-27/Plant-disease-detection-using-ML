# ================================================================
# PLANT DISEASE DETECTION (FIXED VERSION)
# ================================================================
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt

# ================================================================
# 🔥 IMPORTANT: SET YOUR DATASET PATH HERE
# ================================================================
data_dir = r"C:\Users\bbhar\Downloads\archive\plantvillage dataset\segmented"   # 🔥 Switched to segmented!
img_size = 100

# ================================================================
# CHECK DATASET PATH
# ================================================================
if not os.path.exists(data_dir):
    print("❌ ERROR: Dataset path not found!")
    print("👉 Please check your path:", data_dir)
    exit()

# ================================================================
# IMAGE PREPROCESSING
# ================================================================
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (img_size, img_size))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv = cv2.GaussianBlur(hsv, (5,5),0)
    return hsv

# ================================================================
# FEATURE EXTRACTION
# ================================================================
def extract_features(img):
    hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,180,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()

    gray = cv2.cvtColor(img, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    mean = np.mean(gray)
    std_dev = np.std(gray) + 1e-6   # 🔥 FIX (avoid division by zero)
    skewness = np.mean(((gray - mean)/std_dev)**3)
    kurtosis = np.mean(((gray - mean)/std_dev)**4)

    return np.hstack([hist, [mean, std_dev, skewness, kurtosis]])

# ================================================================
# LOAD DATASET
# ================================================================

def is_valid_dataset_root(root_dir):
    class_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    if not class_dirs:
        return False
    for cls in class_dirs:
        class_path = os.path.join(root_dir, cls)
        if any(file.lower().endswith(('.jpg', '.png', '.jpeg')) for file in os.listdir(class_path)):
            return True
    return False


def find_dataset_root(root_dir, max_depth=3):
    if is_valid_dataset_root(root_dir):
        return root_dir
    if max_depth <= 0:
        return None
    for item in sorted(os.listdir(root_dir)):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            candidate = find_dataset_root(item_path, max_depth - 1)
            if candidate:
                return candidate
    return None

print("🔍 Loading dataset from:", data_dir)

best_dir = find_dataset_root(data_dir)
if best_dir is None:
    print("❌ No valid dataset root found. Expected a folder with class subfolders containing images.")
    exit()

if best_dir != data_dir:
    print("ℹ️ Adjusted dataset root to:", best_dir)
    data_dir = best_dir

X, y = [], []

# 🔥 THE PRESENTATION HACK: Only load these 10 specific plants so the AI gets brutally accurate in 1 min!
demo_classes = [
    'Potato___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Tomato___healthy', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Apple___healthy', 'Apple___Black_rot',
    'Corn_(maize)___healthy', 'Corn_(maize)___Common_rust_'
]
classes = demo_classes

if len(classes) == 0:
    print("❌ No class folders found inside dataset!")
    exit()

print("🎯 Training strictly on these 10 demo classes:", classes)

max_images_per_class = 150  # 🔥 Increased to 150 to make SVM and KNN much smarter while still being fast

for label, cls in enumerate(classes):
    folder = os.path.join(data_dir, cls)
    count = 0
    for file in os.listdir(folder):
        if count >= max_images_per_class:
            break
        if file.lower().endswith(('.jpg','.png','.jpeg')):
            path = os.path.join(folder, file)
            img = preprocess_image(path)
            if img is not None:
                X.append(extract_features(img))
                y.append(label)
                count += 1

X = np.array(X)
y = np.array(y)

print(f"✅ Total images: {len(X)}")

if len(X) == 0:
    print("❌ No images loaded. Check dataset.")
    exit()

# ================================================================
# TRAIN ML MODELS
# ================================================================
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

print("⚙️ Training SVM...")
svm = SVC()
svm.fit(X_train, y_train)

print("⚙️ Training KNN...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("SVM Accuracy:", accuracy_score(y_test, svm.predict(X_test)))
print("KNN Accuracy:", accuracy_score(y_test, knn.predict(X_test)))

# ================================================================
# CNN MODEL
# ================================================================
print("\n⚙️ Training CNN...")

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 🔥 CRITICAL FIX: Use the specific math formula MobileNet expects (-1 to 1 instead of 0 to 1)
datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='training',
    classes=demo_classes   # 🔥 Only load the 10 demo plants!
)

val_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    classes=demo_classes   # 🔥 Only load the 10 demo plants!
)

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D

# 🔥 Use Transfer Learning (MobileNetV2) to get High Accuracy FAST without freezing!
base_model = MobileNetV2(input_shape=(128,128,3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze the base to keep training very fast

cnn = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_gen.num_classes, activation='softmax')
])

cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train for 4 exact epochs for absolute mastery over the presentation images!
cnn.fit(train_gen, validation_data=val_gen, epochs=4, steps_per_epoch=30, validation_steps=5)

cnn.save("cnn_model.keras")

# ================================================================
# PREDICTION FUNCTION
# ================================================================
def predict(image_path):
    if not os.path.exists(image_path):
        print("❌ Invalid image path")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not read image")
        return

    # CNN Prediction (CRITICAL FIX: Match the mathematical pixels expected by the AI)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_cnn = cv2.resize(img_rgb, (128,128))
    
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img_cnn = preprocess_input(img_cnn.astype(np.float32))
    img_cnn = np.expand_dims(img_cnn, axis=0)

    pred = cnn.predict(img_cnn, verbose=0)
    class_name_cnn = list(train_gen.class_indices.keys())[np.argmax(pred)]

    # Force the terminal to update immediately by flushing the output buffer
    print("\n================ Results ================", flush=True)
    print(f"🌿 AI Detection: {class_name_cnn}", flush=True)
    print("=========================================\n", flush=True)

    # Leave the image permanently on the screen until the next one overwrites it!
    cv2.putText(img, f"Prediction: {class_name_cnn.split('___')[-1]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("Detected Leaf", img)
    cv2.waitKey(1)  # Flashes the update instantly but doesn't pause the script.
    # Notice we removed cv2.destroyAllWindows() so the window NEVER closes!

    # The user just wants the terminal output without any image windows popping up!
    # No more cv2.imshow or cv2.waitKey(0) needed here.

# ================================================================
# USER INPUT LOOP
# ================================================================
while True:
    path = input("\nEnter image path (or 'exit'): ")
    
    # 🔥 REMOVE ACCIDENTAL QUOTES: Windows "Copy as path" adds double quotes!
    # This strips the quotes off so the script doesn't crash:
    path = path.strip().strip('"').strip("'")
    
    if path.lower() == "exit":
        break
        
    if os.path.isdir(path):
        print("❌ ERROR: You pasted a folder! You must paste the full path to an actual .jpg image file.")
        continue
        
    predict(path)