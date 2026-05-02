import streamlit as st
import cv2
import numpy as np
import pickle
import os
from skimage.feature import hog
from PIL import Image

# Setup Page Configuration
st.set_page_config(
    page_title="Bird Species Identifier",
    page_icon="🐦",
    layout="centered"
)

# Constants
MODEL_PATH = 'model.pkl'
CLASSES_PATH = 'classes.pkl'
IMG_SIZE = (224, 224)

st.title("🐦 Bird Species Identification")
st.markdown("""
This application identifies bird species using classical Machine Learning (**Color Histograms**, **HOG features**, and **SVM**).
Supported Species: **Sparrow, Peacock, Crow, Pigeon, Parrot**
""")

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(CLASSES_PATH, 'rb') as f:
            classes = pickle.load(f)
        return model, classes
    return None, None

model, SPECIES = load_model()

if model is None:
    st.error("Model not found! Please open the Jupyter Notebook (`Bird_Species_Identification.ipynb`) and run all cells to train the model first.")
else:
    st.success("Model successfully loaded! Ready for prediction.")
    
    st.markdown("### Upload a Bird Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        # Load and display the image
        image_pil = Image.open(uploaded_file)
        st.image(image_pil, caption='Uploaded Image', use_container_width=True)
        
        # Convert to OpenCV format (BGR)
        image_np = np.array(image_pil)
        if len(image_np.shape) == 2: # Grayscale to BGR
            image_cv = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.shape[2] == 4: # RGBA to BGR
            image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        else: # RGB to BGR
            image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
        with st.spinner("Extracting features and predicting..."):
            # Preprocess
            image_resized = cv2.resize(image_cv, IMG_SIZE)
            
            # Extract Color Histogram
            hsv_image = cv2.cvtColor(image_resized, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv_image], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            hist_features = hist.flatten()
            
            # Extract HOG
            gray_image = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
            hog_features = hog(
                gray_image, 
                orientations=9, 
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), 
                block_norm='L2-Hys',
                visualize=False
            )
            
            # Combine features
            combined_features = np.hstack([hist_features, hog_features]).reshape(1, -1)
            
            # Predict
            pred_idx = model.predict(combined_features)[0]
            probabilities = model.predict_proba(combined_features)[0]
            confidence = probabilities[pred_idx] * 100
            predicted_class = SPECIES[pred_idx]
            
        # Display Result
        st.markdown("---")
        st.markdown("### Prediction Result")
        
        if confidence > 70:
            st.success(f"**Species:** {predicted_class}")
        elif confidence > 40:
            st.warning(f"**Species:** {predicted_class}")
        else:
            st.error(f"**Species:** {predicted_class}")
            
        st.info(f"**Confidence:** {confidence:.2f}%")
        
        # Display probability distribution
        st.markdown("#### Probability Distribution")
        prob_dict = {SPECIES[i]: float(probabilities[i]*100) for i in range(len(SPECIES))}
        st.bar_chart(prob_dict)
