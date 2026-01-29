import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import tensorflow_hub as hub
import cv2
import os
from io import BytesIO

def load_image(image_file, max_dim):
    """Load and preprocess image from uploaded file with size constraint"""
    img = Image.open(image_file)
    img = np.array(img)
    
    # Resize if image is too large (improves performance)
    shape = img.shape
    long_dim = max(shape[0], shape[1])
    scale = max_dim / long_dim
    
    if scale < 1:
        new_shape = (int(shape[0] * scale), int(shape[1] * scale))
        img = cv2.resize(img, (new_shape[1], new_shape[0]))
    
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = img[tf.newaxis, :]
    return img

@st.cache_resource
def load_model():
    """Load the TensorFlow Hub style transfer model"""
    model_url = "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
    return hub.load(model_url)

# Set page configuration
st.set_page_config(
    page_title="Neural Style Transfer",
    page_icon="🎨",
    layout="wide"
)

# Title and description
st.title("🎨 Style Transfer")

# Add sidebar with information and settings
with st.sidebar:

    
    
    st.header("💡 Tips")
    st.markdown("""
    - Use high-contrast style images for better results
    - Portrait photos work great with painting styles
    - Landscape photos pair well with abstract art
    - Processing may take 10-30 seconds
    """)

# Create two columns for input images
col1, col2 = st.columns(2)

# Column 1: Content Image Upload
with col1:
    st.subheader("📷 Content Image")
    st.caption("The image whose content you want to preserve")
    content_file = st.file_uploader(
        "Upload your content image",
        type=["jpg", "jpeg", "png"],
        key="content"
    )
    
    if content_file is not None:
        content_display = Image.open(content_file)
        display_width = 400
        ratio = display_width / content_display.width
        new_height = int(content_display.height * ratio)
        content_display = content_display.resize((display_width, new_height), Image.LANCZOS)
        st.image(content_display, caption="Content Image", use_container_width=False)

# Column 2: Style Image Upload
with col2:
    st.subheader("🎭 Style Image")
    st.caption("The image whose style you want to apply")
    style_file = st.file_uploader(
        "Upload your style image",
        type=["jpg", "jpeg", "png"],
        key="style"
    )
    
    if style_file is not None:
        style_display = Image.open(style_file)
        display_width = 400
        ratio = display_width / style_display.width
        new_height = int(style_display.height * ratio)
        style_display = style_display.resize((display_width, new_height), Image.LANCZOS)
        st.image(style_display, caption="Style Image", use_container_width=False)


st.header("⚙️ Settings_content")
dimension_content = st.slider(
    "Max Image Dimension (pixels)",
    min_value=512,
    max_value=2048,
    value=1024,
    step=256,
    help="Larger sizes produce better quality but take longer to process"
)

st.markdown("---")

st.header("⚙️ Settings_style")
dimension_style = st.slider(
    "Max Image Dimension (pixels)",
    min_value=64,
    max_value=1024,
    value=384,
    step=64,
    help="Larger sizes produce more style effect"
)

st.markdown("---")

generate_button = st.button(
    "🚀 Generate Stylized Image", 
    type="primary", 
    use_container_width=True,
    disabled=(content_file is None or style_file is None)
)

if generate_button:
    st.subheader("✨ Stylized Result")
    if content_file is not None and style_file is not None:
        # Progress bar
        progress_bar = st.progress(0, text="Initializing...")
        
        try:
            # Load the model
            progress_bar.progress(20, text="Loading model...")
            model = load_model()
            
            # Load and preprocess images
            progress_bar.progress(40, text="Processing images...")
            content_image = load_image(content_file,dimension_content)
            style_image = load_image(style_file,dimension_style)
            
            # Apply style transfer
            progress_bar.progress(60, text="Applying style transfer...")
            stylized_image = model(tf.constant(content_image), tf.constant(style_image))[0]
            
            # Convert to displayable format
            progress_bar.progress(80, text="Finalizing...")
            stylized_image_np = np.squeeze(stylized_image) * 255
            stylized_image_np = np.clip(stylized_image_np, 0, 255).astype(np.uint8)
            
            progress_bar.progress(100, text="Complete!")
            progress_bar.empty()
            
            # Display the result in a centered column
            result_col1, result_col2, result_col3 = st.columns([0.5, 3, 0.5])
            with result_col2:
                st.image(stylized_image_np, caption="Stylized Image", use_container_width=True)
            
            st.success("✅ Style transfer completed successfully!")
            
            # Provide download button
            output_img = Image.fromarray(stylized_image_np)
            buf = BytesIO()
            output_img.save(buf, format="JPEG", quality=95)
            byte_im = buf.getvalue()
            
            download_col1, download_col2, download_col3 = st.columns([1, 2, 1])
            with download_col2:
                st.download_button(
                    label="📥 Download Stylized Image",
                    data=byte_im,
                    file_name="stylized_image.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )     
        except Exception as e:
            progress_bar.empty()
            st.error(f"❌ Error during style transfer: {str(e)}")
            st.info("Try using smaller images or check your internet connection for model download.")
    else:
        st.warning("⚠️ Please upload both content and style images first!")

# Footer
st.markdown("---")