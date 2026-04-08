import streamlit as st
import base64
import os
from groq import Groq

# 1. Page Configuration
st.set_page_config(page_title="Vision AI", page_icon="👁️")
st.title("👁️ Real-Time Scene Analyzer")
st.write("Take a picture, and the AI will analyze the physical environment.")

# 2. Securely load the API key 
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
client = Groq()

# 3. The Camera Widget
picture = st.camera_input("Capture your surroundings:")

if picture:
    with st.spinner("Processing visual data..."):
        # FIX 1: Dynamically get the exact image type from Streamlit (e.g., 'image/png' or 'image/jpeg')
        mime_type = picture.type 
        
        # Convert the captured image into Base64 format
        base64_image = base64.b64encode(picture.getvalue()).decode('utf-8')
        
        # Define the analytical prompt
        analysis_prompt = """You are an expert in visual analysis and physical operations. 
        Describe this scene in detail. If it appears to be a commercial or retail environment, 
        specifically analyze the merchandising, shelf conditions, product visibility, and layout. 
        Otherwise, provide a highly detailed general description of the objects and context."""

        # 4. Call the Vision Model
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": analysis_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                # FIX 2: Inject the correct dynamic mime type into the URL string
                                "url": f"data:{mime_type};base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            temperature=0.5,
            # FIX 3: Explicitly define the maximum token output
            max_tokens=1024 
        )
        
        # 5. Display the output
        st.success("Visual Analysis Complete!")
        st.markdown(chat_completion.choices[0].message.content)
