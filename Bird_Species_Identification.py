#!/usr/bin/env python
# coding: utf-8

# # Bird Species Identification for Biodiversity
# 
# This notebook demonstrates an end-to-end Machine Learning pipeline using classical techniques: **Color Histograms**, **HOG (Histogram of Oriented Gradients)**, and **SVM (Support Vector Machine)**.
# 
# ## Objectives
# 1. **Load Raw Images**: Read images from our dataset of 5 bird species.
# 2. **Preprocess Images**: Resize and convert to grayscale/HSV for feature extraction.
# 3. **Extract Features**: Use Color Histograms to capture plumage patterns and HOG to capture structural shapes.
# 4. **Train an SVM Classifier**: Train a Support Vector Machine on the extracted features.
# 5. **Evaluate the Model**: Output the accuracy and visualize the Confusion Matrix.

# In[ ]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from skimage.feature import hog
from skimage import exposure
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Setup
DATASET_DIR = 'dataset'
IMG_SIZE = (224, 224)
SPECIES = ['Sparrow', 'Peacock', 'Crow', 'Pigeon', 'Parrot']


# ## 1. Raw Images
# Let's visualize one raw image from each class in our dataset.

# In[ ]:


plt.figure(figsize=(15, 5))

sample_images = []

for i, bird in enumerate(SPECIES):
    bird_dir = os.path.join(DATASET_DIR, bird)
    if os.path.exists(bird_dir):
        img_name = os.listdir(bird_dir)[0]  # Get the first image
        img_path = os.path.join(bird_dir, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            sample_images.append((bird, img_rgb, img_path))
            plt.subplot(1, len(SPECIES), i + 1)
            plt.imshow(img_rgb)
            plt.title(bird)
            plt.axis('off')

plt.tight_layout()
plt.show()


# ## 2. Preprocessing & Feature Extraction Visualization
# We will take one image and show its grayscale version, its Color Histogram, and its HOG visualization.

# In[ ]:


if sample_images:
    bird_name, img_rgb, img_path = sample_images[0]

    # 1. Resize
    img_resized = cv2.resize(img_rgb, IMG_SIZE)

    # 2. Grayscale
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)

    # 3. HOG Extraction
    fd, hog_image = hog(
        img_gray, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), visualize=True
    )
    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_resized)
    axes[0].set_title(f'Original Resized ({bird_name})')
    axes[0].axis('off')

    axes[1].imshow(img_gray, cmap='gray')
    axes[1].set_title('Grayscale Image')
    axes[1].axis('off')

    axes[2].imshow(hog_image_rescaled, cmap='gray')
    axes[2].set_title('HOG Features Visualization')
    axes[2].axis('off')

    plt.show()


# ## 3. Full Dataset Feature Extraction
# Now we process all 200 images, extracting Color Histograms and HOG features.

# In[ ]:


def extract_features(image):
    # Color Histogram (HSV)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_image], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    hist_features = hist.flatten()

    # HOG Features
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog_features = hog(
        gray_image, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False
    )

    # Concatenate
    return np.hstack([hist_features, hog_features])

X = []
y = []

print("Extracting features from dataset...")
for label_idx, bird in enumerate(SPECIES):
    bird_dir = os.path.join(DATASET_DIR, bird)
    if not os.path.exists(bird_dir): continue

    count = 0
    for img_name in os.listdir(bird_dir):
        img_path = os.path.join(bird_dir, img_name)
        image = cv2.imread(img_path)
        if image is not None:
            image_resized = cv2.resize(image, IMG_SIZE)
            features = extract_features(image_resized)
            X.append(features)
            y.append(label_idx)
            count += 1
    print(f"{bird}: Processed {count} images.")

X = np.array(X)
y = np.array(y)
print(f"\nFinal Feature Matrix Shape: {X.shape}")


# ## 4. SVM Training and Evaluation
# We split the dataset into 80% training and 20% testing sets. We use a Support Vector Machine with an RBF kernel.

# In[ ]:


if len(X) > 0:
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Initialize and Train SVM
    svm_model = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale')
    print("Training SVM Model...")
    svm_model.fit(X_train, y_train)
    print("Training Complete!")

    # Predictions
    y_pred = svm_model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=SPECIES))


# ## 5. Confusion Matrix
# Let's visualize where the model is making correct predictions vs misclassifications.

# In[ ]:


if len(X) > 0:
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=SPECIES, yticklabels=SPECIES)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.show()


# ## 6. Save Model
# We save the trained SVM model and the class names so our Streamlit app can use them.

# In[ ]:


if len(X) > 0:
    with open('model.pkl', 'wb') as f:
        pickle.dump(svm_model, f)
    with open('classes.pkl', 'wb') as f:
        pickle.dump(SPECIES, f)
    print("Model saved to 'model.pkl' and 'classes.pkl'. Ready for Streamlit!")

