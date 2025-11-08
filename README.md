# 🌱 Plant Disease Prediction App


This is a **Plant Disease Prediction** project using **Python, Streamlit, and Machine Learning models**.  
The app allows you to upload a leaf image and predicts the disease using a **pre-trained `.pkl` model**.  
It also supports **Grad-CAM heatmap visualization** for better interpretability.

---

## 🌟 Features

- Predict diseases for plant leaves (Tomato, Potato, Corn, etc.)
- Upload leaf images (`jpg/png/jpeg`) via Streamlit
- Displays predicted disease with probability
- Grad-CAM heatmap to visualize affected regions
- Automatically downloads `.pkl` model from Google Drive if not present

---

## 📂 Project Files

- **PlantDisease.ipynb** – Jupyter Notebook for training and testing the model
- **app.py** – Streamlit app to run predictions
- **plant_model.pkl** – Pre-trained model stored on Google Drive


---

## 💻 Tech Stack

- Python 3.x  
- Streamlit for interactive UI  
- Scikit-learn / Keras / TensorFlow for ML models  
- OpenCV & PIL for image processing  
- Matplotlib for visualization  
- gdown for downloading model from Google Drive

---
