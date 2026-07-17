import os
import sys
import torch
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

# Ensure task directory is in search path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset import CharacterDataset, HandwrittenWordDataset, get_char_mapping
from models import DigitCharCNN, CRNN
from segmentation import segment_characters
from train import train_cnn, train_crnn, decode_predictions

# Page config
st.set_page_config(
    page_title="Handwritten Character & Word Recognizer",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Premium CSS (Outfit Font, Glassmorphism, Sleek Dark-Mode Accents)
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        * {
            font-family: 'Outfit', sans-serif;
        }
        
        .main {
            background-color: #0d0f12;
            color: #e3e6eb;
        }
        
        h1, h2, h3, h4 {
            color: #ffffff;
            font-weight: 800 !important;
            letter-spacing: -0.5px;
        }
        
        .title-container {
            background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
            padding: 2.5rem;
            border-radius: 16px;
            border: 1px solid #374151;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            text-align: center;
        }
        
        .title-gradient {
            background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem !important;
            margin-bottom: 0.5rem;
        }
        
        .subtitle {
            font-size: 1.2rem;
            color: #9ca3af;
            font-weight: 300;
        }
        
        .card {
            background: rgba(31, 41, 55, 0.4);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        
        .card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 24px rgba(99, 102, 241, 0.15);
            border-color: rgba(99, 102, 241, 0.3);
        }
        
        .result-box {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            border-radius: 12px;
            padding: 2rem;
            text-align: center;
            color: white;
            box-shadow: 0 8px 32px rgba(99, 102, 241, 0.3);
        }
        
        .result-text {
            font-size: 4rem;
            font-weight: 800;
            line-height: 1;
            margin: 0.5rem 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .result-label {
            font-size: 1rem;
            text-transform: uppercase;
            letter-spacing: 2px;
            color: #e0e7ff;
            font-weight: 600;
        }
        
        /* Custom progress bar color */
        .stProgress > div > div > div > div {
            background-color: #6366f1;
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
        }
        
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            background-color: #1f2937;
            border-radius: 8px;
            color: #9ca3af;
            font-weight: 600;
            border: 1px solid #374151;
            padding: 0 24px;
        }
        
        .stTabs [data-baseweb="tab"]:hover {
            color: #ffffff;
            background-color: #374151;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #6366f1 0%, #7c3aed 100%) !important;
            color: white !important;
            border: none !important;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
        }
    </style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE & INITIALIZATION -----------------

if "current_dataset" not in st.session_state:
    st.session_state.current_dataset = "mnist"

# Sidebar options
st.sidebar.markdown("### Model Config")
dataset_choice = st.sidebar.selectbox(
    "Dataset Selector",
    options=["mnist", "emnist"],
    format_func=lambda x: "MNIST (Digits 0-9)" if x == "mnist" else "EMNIST Letters (A-Z)",
    key="dataset_select"
)

# If dataset changed, reset cached models
if dataset_choice != st.session_state.current_dataset:
    st.session_state.current_dataset = dataset_choice
    st.session_state.pop("cnn_model", None)
    st.session_state.pop("crnn_model", None)

dataset_name = st.session_state.current_dataset
chars, char_to_idx, idx_to_char = get_char_mapping(dataset_name)

@st.cache_resource
def load_cnn_model(dataset):
    model_path = f"models/cnn_model_{dataset}.pth"
    device = torch.device("cpu")
    num_classes = len(get_char_mapping(dataset)[0])
    
    model = DigitCharCNN(num_classes=num_classes)
    
    # If weights don't exist, train a fast model
    if not os.path.exists(model_path):
        with st.spinner(f"Model weights not found. Training a fast CNN on {dataset.upper()} (Subset) on CPU..."):
            train_cnn(dataset_name=dataset, epochs=1, batch_size=128, subset_size=10000)
            
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

@st.cache_resource
def load_crnn_model(dataset):
    model_path = f"models/crnn_model_{dataset}.pth"
    device = torch.device("cpu")
    num_classes = len(get_char_mapping(dataset)[0])
    
    model = CRNN(num_classes=num_classes)
    
    # If weights don't exist, train a fast model
    if not os.path.exists(model_path):
        with st.spinner(f"CRNN weights not found. Training a fast CRNN on {dataset.upper()} (Subset) on CPU..."):
            train_crnn(dataset_name=dataset, epochs=2, batch_size=128, subset_size=2000)
            
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

# Load models
cnn_model = load_cnn_model(dataset_name)
crnn_model = load_crnn_model(dataset_name)

# Unified UI Title
st.markdown("""
    <div class="title-container">
        <div class="title-gradient">Handwritten Character Recognition</div>
        <div class="subtitle">Identify handwritten digits, letters, and full words using PyTorch CNN & CRNN architectures</div>
    </div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs([
    "✍️ Canvas & CNN", 
    "🧩 Word Segmentation (CNN Pipeline)", 
    "📈 Sequence Recognition (CRNN)"
])

# ----------------- TAB 1: CANVAS & CNN -----------------
with tab1:
    st.markdown("### Draw a Character")
    st.write("Draw a single digit (0-9) or an uppercase letter (A-Z) in the canvas below, depending on the active dataset.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        # Create drawing canvas
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Clear canvas instruction
        st.caption("Tip: Use the trash bin button at the bottom of the canvas to clear.")
        
    with col2:
        if canvas_result.image_data is not None:
            # Check if user has drawn anything (sum of pixel values > 0)
            img_data = canvas_result.image_data
            is_drawn = np.sum(img_data[:, :, :3]) > 0
            
            if is_drawn:
                # Convert canvas output to grayscale crop
                img_gray = cv2.cvtColor(img_data.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
                
                # Apply character preprocessing
                from segmentation import preprocess_for_cnn
                # Bounding box of drawing to crop close
                contours, _ = cv2.findContours(img_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) > 0:
                    # Crop to drawn content only
                    x, y, w, h = cv2.boundingRect(contours[0])
                    for cnt in contours:
                        nx, ny, nw, nh = cv2.boundingRect(cnt)
                        x = min(x, nx)
                        y = min(y, ny)
                        w = max(x + w, nx + nw) - x
                        h = max(y + h, ny + nh) - y
                    
                    crop = img_gray[y:y+h, x:x+w]
                    tensor_img, visual_crop = preprocess_for_cnn(crop)
                else:
                    tensor_img, visual_crop = preprocess_for_cnn(img_gray)
                
                # Model inference
                with torch.no_grad():
                    logits = cnn_model(tensor_img)
                    probs = torch.nn.functional.softmax(logits, dim=1).squeeze(0).numpy()
                    
                pred_class = np.argmax(probs)
                pred_char = chars[pred_class]
                confidence = probs[pred_class] * 100
                
                # Layout results
                res_col1, res_col2 = st.columns([1, 1.2])
                with res_col1:
                    st.markdown(f"""
                        <div class="result-box">
                            <div class="result-label">CNN Prediction</div>
                            <div class="result-text">{pred_char}</div>
                            <div class="result-label">Confidence: {confidence:.1f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Display 28x28 preprocessed crop
                    st.write("")
                    st.image(visual_crop, caption="Model input (28x28 crop)", width=120)
                    
                with res_col2:
                    st.markdown("##### Class Probabilities")
                    # Chart probabilities
                    chart_data = {
                        "Character": chars,
                        "Probability": probs
                    }
                    st.bar_chart(data=chart_data, x="Character", y="Probability", height=230)
            else:
                st.info("Draw on the canvas to see predictions in real-time.")

# ----------------- TAB 2: WORD SEGMENTATION (CNN) -----------------
with tab2:
    st.markdown("### Character Segmentation OCR Pipeline")
    st.write("This pipeline segments a handwritten word image into individual characters using OpenCV contours, then classifies each character using the CNN model.")
    
    # Options for input
    word_input_mode = st.radio("Select Input Mode", ["Generate Synthetic Sample Word", "Upload Custom Image"], horizontal=True)
    
    raw_word_image = None
    gt_word = ""
    
    if word_input_mode == "Generate Synthetic Sample Word":
        # Create a synthetic dataset item
        @st.cache_resource
        def get_sample_generator(dataset):
            char_data = CharacterDataset(dataset_name=dataset, train=False, download=True)
            return HandwrittenWordDataset(char_data, num_samples=100)
            
        generator = get_sample_generator(dataset_name)
        
        # User input or random generation
        col_ctrl1, col_ctrl2 = st.columns([1, 2])
        with col_ctrl1:
            if st.button("🔄 Generate Another Word"):
                st.cache_resource.clear()
                
        # Sample an item
        sample_idx = 0
        word_tensor, _, _, gt_word = generator[sample_idx]
        
        # Convert tensor to image for OpenCV segmentation
        # word_tensor is (1, 32, 160) normalized to [-1, 1]
        word_np = word_tensor.squeeze(0).numpy()
        word_np = ((word_np * 0.5 + 0.5) * 255.0).astype(np.uint8)
        raw_word_image = word_np
        
    else:
        uploaded_file = st.file_uploader("Upload a handwritten word image (dark text on light background preferred)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            raw_word_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
    if raw_word_image is not None:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        col_img1, col_img2, col_img3 = st.columns([1, 1, 1])
        
        # Run segmentation
        segmented_chars, thresh, annotated = segment_characters(raw_word_image)
        
        with col_img1:
            st.image(raw_word_image, caption="Original Image", use_container_width=True)
        with col_img2:
            st.image(thresh, caption="Binarized Image (Otsu's Threshold)", use_container_width=True)
        with col_img3:
            st.image(annotated, caption="Annotated Bounding Boxes", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Predictions
        if len(segmented_chars) > 0:
            st.markdown("### Segmented Characters & CNN Predictions")
            
            # Predict each character
            pred_word = []
            cols = st.columns(min(len(segmented_chars), 10))
            
            for idx, char_info in enumerate(segmented_chars):
                tensor_crop = char_info['tensor']
                visual_crop = char_info['visual_crop']
                
                with torch.no_grad():
                    logits = cnn_model(tensor_crop)
                    probs = torch.nn.functional.softmax(logits, dim=1).squeeze(0).numpy()
                    
                pred_class = np.argmax(probs)
                pred_char = chars[pred_class]
                confidence = probs[pred_class] * 100
                pred_word.append(pred_char)
                
                # Show in grid
                col_idx = idx % 10
                with cols[col_idx]:
                    st.image(visual_crop, caption=f"Char {idx+1}", width=70)
                    st.markdown(f"**Pred:** `{pred_char}`")
                    st.caption(f"{confidence:.0f}% conf")
                    
            # Output Result card
            final_pred_str = "".join(pred_word)
            
            st.markdown("---")
            out_col1, out_col2 = st.columns([1, 1])
            with out_col1:
                st.markdown(f"""
                    <div class="result-box" style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); box-shadow: 0 8px 32px rgba(16, 185, 129, 0.3)">
                        <div class="result-label">Reconstructed Word</div>
                        <div class="result-text" style="font-size: 3.5rem;">{final_pred_str}</div>
                    </div>
                """, unsafe_allow_html=True)
            with out_col2:
                if gt_word:
                    st.write("")
                    st.write(f"**Ground Truth Label:** `{gt_word}`")
                    is_correct = final_pred_str.upper() == gt_word.upper()
                    st.write(f"**Perfect Match:** {'✅ Yes' if is_correct else '❌ No'}")
                    st.write("Character segmentation is sensitive to character spaces. If letters overlap, they may segment as a single block. End-to-end CRNN sequence modeling (next tab) resolves this issue!")
        else:
            st.warning("No characters segmented! Make sure the text is clear and the background is contrasting.")

# ----------------- TAB 3: SEQUENCE MODELING (CRNN) -----------------
with tab3:
    st.markdown("### End-to-End Sequence Recognition (CRNN)")
    st.write("A Convolutional Recurrent Neural Network (CRNN) avoids manual character segmentation. It extracts sequence features horizontally, models character transition probabilities using LSTMs, and decodes the string using Connectionist Temporal Classification (CTC).")
    
    # 1. Synthesize a word
    st.markdown("##### Generate Test Sequence")
    test_word = st.text_input(
        f"Enter a custom word to synthesize ({'digits only' if dataset_name == 'mnist' else 'uppercase A-Z only'}):",
        value="5298" if dataset_name == "mnist" else "HELLO"
    ).upper()
    
    # Clean input
    test_word = "".join([c for c in test_word if c in chars])
    if not test_word:
        test_word = "2026" if dataset_name == "mnist" else "DREAM"
        
    st.caption(f"Active characters: `{test_word}`")
    
    # 2. Draw synthetic word
    # Load generators
    char_gen = CharacterDataset(dataset_name=dataset_name, train=False, download=True)
    
    char_imgs = []
    for char in test_word:
        img = char_gen.sample_char_image(char)
        char_imgs.append(img.squeeze(0).numpy())
    
    word_img_np = np.hstack(char_imgs)
    word_img_np = ((word_img_np * 0.5 + 0.5) * 255.0).astype(np.uint8)
    word_pil = Image.fromarray(word_img_np).resize((160, 32), Image.Resampling.BILINEAR)
    
    # Normalize tensor
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    word_tensor = transform(word_pil).unsqueeze(0) # (1, 1, 32, 160)
    
    col_crnn1, col_crnn2 = st.columns([1, 1])
    
    with col_crnn1:
        st.markdown('<div class="card" style="text-align: center;">', unsafe_allow_html=True)
        st.markdown("**Synthesized Word Image (160x32 input to CRNN)**")
        st.image(word_pil, width=320)
        st.markdown('</div>', unsafe_allow_html=True)
        
    # 3. Model Inference
    with torch.no_grad():
        # log_probs shape: (Seq_Len=40, Batch=1, Classes+1)
        log_probs = crnn_model(word_tensor)
        
    # CTC Decoding Details
    # Greedy decode
    preds = log_probs.argmax(dim=2).squeeze(1).numpy() # Shape: (40,)
    
    # Show time steps visualization
    with col_crnn2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("##### CRNN CTC Decoding Process")
        
        # Print outputs over time
        st.write("**Time steps (40 columns of visual features):**")
        
        # Display letters per time step
        time_step_chars = []
        for token in preds:
            if token == 0:
                time_step_chars.append("-") # CTC Blank
            else:
                time_step_chars.append(idx_to_char[token - 1])
                
        # Group into blocks of 10 for readability
        for i in range(0, 40, 10):
            st.code(f"Steps {i:02d}-{i+9:02d}: " + " | ".join(time_step_chars[i:i+10]))
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    # De-duplicate and remove blank
    collapsed_tokens = []
    prev_token = None
    for token in preds:
        if token != 0:
            if token != prev_token:
                collapsed_tokens.append(token)
        prev_token = token
        
    decoded_text = "".join(idx_to_char[t - 1] for t in collapsed_tokens)
    
    # Display Result
    st.markdown("---")
    res_crnn1, res_crnn2 = st.columns([1, 1])
    with res_crnn1:
        st.markdown(f"""
            <div class="result-box" style="background: linear-gradient(135deg, #ec4899 0%, #f43f5e 100%); box-shadow: 0 8px 32px rgba(236, 72, 153, 0.3)">
                <div class="result-label">CRNN Sequence Prediction</div>
                <div class="result-text" style="font-size: 3.5rem;">{decoded_text}</div>
            </div>
        """, unsafe_allow_html=True)
    with res_crnn2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write(f"**Target String:** `{test_word}`")
        st.write(f"**Collapsed Tokens:** `{collapsed_tokens}`")
        is_crnn_correct = decoded_text.upper() == test_word.upper()
        st.write(f"**Match:** {'✅ Yes' if is_crnn_correct else '❌ No (Model may need longer training)'}")
        st.write("End-to-end CRNN utilizes Bi-LSTM temporal cells to identify sequential dependencies. Because letters are processed as a continuous signal, it has high tolerance for character overlap and spacing anomalies.")
        st.markdown('</div>', unsafe_allow_html=True)

# ----------------- SIDEBAR INFO & RETRAINING -----------------
st.sidebar.markdown("---")
st.sidebar.markdown("### Retrain Models")
st.sidebar.write("Train models directly on CPU with custom configurations.")

# Train CNN block
with st.sidebar.expander("⚙️ Train CNN Classifier"):
    cnn_epochs = st.slider("CNN Epochs", 1, 5, 2, key="cnn_ep")
    cnn_sub = st.slider("Training Samples", 2000, 20000, 10000, step=2000, key="cnn_sub")
    if st.button("🚀 Train CNN Model"):
        status_bar = st.progress(0)
        with st.spinner("Training CNN..."):
            train_cnn(dataset_name=dataset_name, epochs=cnn_epochs, subset_size=cnn_sub)
            st.cache_resource.clear()
            st.success("CNN Trained successfully!")
            st.rerun()

# Train CRNN block
with st.sidebar.expander("⚙️ Train CRNN Recognizer"):
    crnn_epochs = st.slider("CRNN Epochs", 1, 10, 5, key="crnn_ep")
    crnn_sub = st.slider("Training Samples", 500, 5000, 2000, step=500, key="crnn_sub")
    if st.button("🚀 Train CRNN Model"):
        status_bar = st.progress(0)
        with st.spinner("Training CRNN..."):
            train_crnn(dataset_name=dataset_name, epochs=crnn_epochs, subset_size=crnn_sub)
            st.cache_resource.clear()
            st.success("CRNN Trained successfully!")
            st.rerun()
