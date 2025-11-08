import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import cv2

# ---------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------
st.set_page_config(page_title="🌿 Plant Disease Prediction", layout="wide")
st.title("🌱 Plant Disease Detection App")
st.write("Upload a leaf image to detect the plant disease using a trained CNN model.")



# ------------------ Supported Plants UI ------------------
st.subheader("📝 Supported Plants & Diseases")

plants_info = {
    "Apple": ["Scab", "Black Rot", "Cedar Apple Rust", "Healthy"],
    "Corn": ["Common Rust", "Northern Leaf Blight", "Healthy"],
    "Grape": ["Black Rot", "Esca (Black Measles)", "Leaf Blight (Isariopsis Leaf Spot)", "Healthy"]
}

# Display as UI cards
for plant, diseases in plants_info.items():
    with st.expander(f"🌿 {plant}"):
        st.write("**Possible Diseases:**")
        for disease in diseases:
            st.write(f"- {disease}")




# ---------------------------------------------------
# Supported Classes
# ---------------------------------------------------
CLASS_NAMES = [
    'Apple___Scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight',
    'Corn___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy'
]

# ---------------------------------------------------
# Disease Information & Remedies
# ---------------------------------------------------
DISEASE_INFO = {
    'Apple___Scab': {
        'plant': 'Apple',
        'status': 'Unhealthy (Diseased)',
        'description': 'Dark, scabby lesions appear on leaves and fruits. Severe infection can deform leaves and reduce yield.',
        'remedy': [
            'Remove and destroy infected leaves and fruits.',
            'Apply fungicides like Captan or Mancozeb as per local agricultural guidance.',
            'Ensure good air circulation around trees by pruning.',
            'Avoid overhead watering.'
        ]
    },
    'Apple___Black_rot': {
        'plant': 'Apple',
        'status': 'Unhealthy (Diseased)',
        'description': 'Circular dark spots appear on leaves and fruit rot develops.',
        'remedy': [
            'Prune and destroy infected twigs, leaves, and fruits.',
            'Use fungicides such as thiophanate-methyl or copper-based sprays.',
            'Maintain field hygiene by removing fallen debris.'
        ]
    },
    'Apple___Cedar_apple_rust': {
        'plant': 'Apple',
        'status': 'Unhealthy (Diseased)',
        'description': 'Yellow-orange spots appear on the upper leaf surface; rust-like structures on the underside.',
        'remedy': [
            'Remove infected leaves early.',
            'Avoid planting apples near cedar or juniper trees.',
            'Use recommended fungicides during early growth stages.'
        ]
    },
    'Apple___healthy': {
        'plant': 'Apple',
        'status': 'Healthy',
        'description': 'The leaf looks healthy with no visible signs of disease.',
        'remedy': [
            'Maintain regular irrigation and nutrient balance.',
            'Continue preventive care like pruning and balanced fertilization.'
        ]
    },
    'Corn___Common_rust': {
        'plant': 'Corn',
        'status': 'Unhealthy (Diseased)',
        'description': 'Small reddish-brown pustules appear on leaves, reducing photosynthesis.',
        'remedy': [
            'Plant rust-resistant corn varieties.',
            'Avoid dense planting for good airflow.',
            'Apply fungicides if infection is severe.'
        ]
    },
    'Corn___Northern_Leaf_Blight': {
        'plant': 'Corn',
        'status': 'Unhealthy (Diseased)',
        'description': 'Long, elliptical grayish lesions on leaves caused by fungus.',
        'remedy': [
            'Rotate crops and destroy infected residue.',
            'Use resistant hybrids.',
            'Apply fungicides early if symptoms appear.'
        ]
    },
    'Corn___healthy': {
        'plant': 'Corn',
        'status': 'Healthy',
        'description': 'The corn leaf is green and healthy.',
        'remedy': [
            'Keep fields weed-free and well-drained.',
            'Monitor regularly for early signs of infection.'
        ]
    },
    'Grape___Black_rot': {
        'plant': 'Grape',
        'status': 'Unhealthy (Diseased)',
        'description': 'Dark brown spots on leaves; black shriveled fruit indicates infection.',
        'remedy': [
            'Remove infected plant parts.',
            'Use fungicides like Captan or copper-based ones.',
            'Improve vineyard ventilation and reduce humidity.'
        ]
    },
    'Grape___Esca_(Black_Measles)': {
        'plant': 'Grape',
        'status': 'Unhealthy (Diseased)',
        'description': 'Leaves show tiger-stripe patterns; berries shrivel and darken.',
        'remedy': [
            'Remove and burn infected wood.',
            'Avoid excessive pruning.',
            'Ensure proper soil drainage.'
        ]
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'plant': 'Grape',
        'status': 'Unhealthy (Diseased)',
        'description': 'Dark brown to black angular spots on leaves; causes leaf drop.',
        'remedy': [
            'Remove affected leaves.',
            'Spray copper-based fungicides.',
            'Provide better air circulation between vines.'
        ]
    },
    'Grape___healthy': {
        'plant': 'Grape',
        'status': 'Healthy',
        'description': 'The grape leaf appears normal and free from disease.',
        'remedy': [
            'Maintain proper pruning and spacing.',
            'Monitor regularly for signs of infection.'
        ]
    }
}

# ---------------------------------------------------
# Load Models
# ---------------------------------------------------
@st.cache_resource
def load_h5_model():
    return tf.keras.models.load_model("plant_disease_cnn_model.h5")

@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="plant_disease_model.tflite")
    interpreter.allocate_tensors()
    return interpreter

model_option = st.selectbox("🔧 Choose Model Type", ["Keras (.h5)", "TensorFlow Lite (.tflite)"])

if model_option == "Keras (.h5)":
    model = load_h5_model()
    st.success("✅ Loaded Keras model successfully!")
else:
    interpreter = load_tflite_model()
    st.success("✅ Loaded TensorFlow Lite model successfully!")

# ---------------------------------------------------
# Upload Image
# ---------------------------------------------------
uploaded_file = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Leaf Image", use_container_width=True)

    img_resized = img.resize((128, 128))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # ---------------- Predict ----------------
    if model_option == "Keras (.h5)":
        preds = model.predict(img_array)
        pred_index = np.argmax(preds[0])
        pred_class = CLASS_NAMES[pred_index]
        confidence = np.max(preds) * 100
    else:
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        interpreter.set_tensor(input_details[0]['index'], img_array.astype(np.float32))
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        pred_index = np.argmax(output_data[0])
        pred_class = CLASS_NAMES[pred_index]
        confidence = np.max(output_data) * 100

    # ---------------- Prediction Result ----------------
    st.subheader("✅ Prediction Result")
    info = DISEASE_INFO.get(pred_class, {})
    st.success(f"**Plant:** {info.get('plant', 'Unknown')}")
    st.info(f"**Condition:** {info.get('status', 'Unknown')}")
    st.write(f"**Disease/Health:** {pred_class}")
    st.write(f"**Confidence:** {confidence:.2f}%")
    st.write(f"**Description:** {info.get('description', 'No description available.')}")

    # ---------------- Remedies ----------------
    st.subheader("🩺 Remedies & Prevention Tips")
    for tip in info.get('remedy', ["No remedy information available."]):
        st.write(f"- {tip}")


   # ---------------- Detailed Guidance ----------------
st.subheader("🩺 Detailed Guidance for Disease & Plant Care")

# Ensure pred_class and DISEASE_INFO exist
if 'pred_class' in locals() and 'DISEASE_INFO' in globals():
    if pred_class in DISEASE_INFO:
        disease_data = DISEASE_INFO[pred_class]

        # Safely get description
        description = disease_data.get('description', 'No description available.')
        st.markdown(f"**Problem / Symptoms:** {description}")

        # Remedies
        remedies = disease_data.get('remedy', [])
        if remedies:
            st.markdown("**Recommended Remedies / Solutions:**")
            for idx, tip in enumerate(remedies, start=1):
                st.write(f"{idx}. {tip}")
        else:
            st.write("No remedies available.")

        # Prevention Tips
        st.markdown("**Prevention Tips / What to Avoid:**")
        status = disease_data.get('status', 'Unknown')
        if status == "Healthy":
            st.write("- Maintain regular care and monitoring.")
            st.write("- Ensure balanced watering and nutrition.")
        else:
            st.write("- Avoid overhead watering which can spread fungus.")
            st.write("- Remove infected leaves and fruits immediately.")
            st.write("- Keep proper spacing between plants for airflow.")

        # Extra Actions
        st.markdown("**Extra Actions / What else you can do:**")
        plant = disease_data.get('plant', '')
        if plant == "Apple":
            st.write("- Plant resistant apple varieties.")
            st.write("- Monitor cedar or juniper trees nearby for rust spread.")
        elif plant == "Corn":
            st.write("- Rotate crops seasonally to reduce disease build-up.")
            st.write("- Monitor humidity and soil drainage.")
        elif plant == "Grape":
            st.write("- Prune vines regularly for better sunlight and airflow.")
            st.write("- Check soil and remove debris to prevent fungal spread.")
        else:
            st.write("- Follow general plant care practices.")
    else:
        st.write("No detailed information available for this class.")
else:
    st.write("Prediction class or disease information not available.")


# ---------------- Grad-CAM ----------------
if model_option == "Keras (.h5)":
    st.subheader("🌡 Grad-CAM Heatmap Visualization")

    # ------------------- Preprocess Image -------------------
    if 'img' in locals():
        # Resize to model input size (replace with your model's input shape)
        target_size = model.input_shape[1:3]  # usually (height, width)
        img_resized = img.resize(target_size)
        
        # Convert to array and expand dims for batch
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalize if model was trained with normalization
        img_array = img_array / 255.0
    else:
        st.warning("⚠️ No image uploaded to generate Grad-CAM.")
        img_array = None

    if img_array is not None:
        def get_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index):
            grad_model = tf.keras.models.Model(
                [model.inputs],
                [model.get_layer(last_conv_layer_name).output, model.output]
            )
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array)

                if isinstance(predictions, list):
                    predictions = predictions[0]
                predictions = tf.convert_to_tensor(predictions)

                pred_index = min(int(pred_index), predictions.shape[-1] - 1)
                class_channel = predictions[:, pred_index]

            grads = tape.gradient(class_channel, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
            heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-8)
            return heatmap

        # Find last Conv2D layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer.name
                break

        if last_conv_layer:
            # pred_index should come from model prediction
            preds = model.predict(img_array)
            pred_index = np.argmax(preds[0])

            heatmap = get_gradcam_heatmap(model, img_array, last_conv_layer, pred_index)
            heatmap = cv2.resize(heatmap, (img.size[0], img.size[1]))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

            superimposed_img = cv2.addWeighted(np.array(img), 0.7, heatmap, 0.3, 0)
            st.image(superimposed_img, caption="Grad-CAM Heatmap", use_container_width=True)
        else:
            st.warning("⚠️ No Conv2D layer found for Grad-CAM visualization.")

   
   

# ---------------- Conclusion ----------------
st.write("---")
st.subheader("📌 Conclusion")
st.write("""
This Plant Disease Detection App can analyze leaf images of the following plants:
- Apple
- Corn
- Grape

You can upload images of their leaves to detect whether they are healthy or affected by a disease. 
The app provides a confidence score, disease description, remedies, prevention tips, and Grad-CAM visualization to highlight affected areas.
""")

st.caption("👨‍💻 Developed by Aman Kumar | Powered by TensorFlow & Streamlit")
