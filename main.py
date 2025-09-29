import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Extract features using color histogram
def extract_features(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (128, 128))
    hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8],
                        [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

# Load dataset
healthy_dir = "dataset/healthy"
diseased_dir = "dataset/Diseased"

features = []
labels = []

for filename in os.listdir(healthy_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        path = os.path.join(healthy_dir, filename)
        features.append(extract_features(path))
        labels.append(0)  # Healthy

for filename in os.listdir(diseased_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        path = os.path.join(diseased_dir, filename)
        features.append(extract_features(path))
        labels.append(1)  # Diseased

X = np.array(features)
y = np.array(labels)

print(f"Total samples: {len(y)}")

# Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ✅ Predict a single image (change the path below)
def predict_image(image_path):
    feat = extract_features(image_path).reshape(1, -1)
    prediction = model.predict(feat)
    probability = model.predict_proba(feat).max()
    
    label = "Healthy Leaf" if prediction[0] == 0 else "Diseased Leaf"
    print(f"\nPrediction: {label} ({probability * 100:.2f}%)")

    # Show image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(f"{label} ({probability * 100:.2f}%)")
    plt.axis('off')
    plt.show()

# 🖼 Replace 'test.jpg' with your own test image path
predict_image("D:/Foss/mle2/dataset/Diseased/Mosaic Disease (101).jpg")
