import streamlit as st
import requests
from PIL import Image
import io

# Backend URL
API_URL = "http://localhost:8000/chat"

st.set_page_config(page_title="MedGemma HealthMate", page_icon="🩺")

st.title("🩺 HealthMate (Powered by MedGemma)")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("image"):
            st.image(message["image"], width=200)

# Input for new message
prompt = st.chat_input("Ask a medical question...")
uploaded_file = st.sidebar.file_uploader("Upload Medical Image (Optional)", type=["jpg", "png", "jpeg"])

if prompt:
    # 1. Display User Message
    with st.chat_message("user"):
        st.markdown(prompt)
        image_data = None
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, width=200)
            # Reset pointer for upload
            uploaded_file.seek(0)
            image_data = uploaded_file.read()

    # 2. Add to history
    st.session_state.messages.append({"role": "user", "content": prompt, "image": image_data})

    # 3. Call Backend
    with st.chat_message("assistant"):
        with st.spinner("Consulting MedGemma..."):
            try:
                files = {"image": ("image.jpg", image_data, "image/jpeg")} if image_data else None
                data = {"prompt": prompt}
                
                response = requests.post(API_URL, data=data, files=files)
                
                if response.status_code == 200:
                    med_response = response.json().get("response", "Error: No response")
                    st.markdown(med_response)
                    st.session_state.messages.append({"role": "assistant", "content": med_response})
                else:
                    st.error(f"Error {response.status_code}: {response.text}")
            except Exception as e:
                st.error(f"Connection Error: {e}")
