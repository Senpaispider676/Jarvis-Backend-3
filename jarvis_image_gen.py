# jarvis_image_gen.py

import os
import google.generativeai as genai
from datetime import datetime

# Make sure GOOGLE_API_KEY is set
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def generate_image(prompt: str, save_dir: str = "generated_images") -> str:
    """
    Generate an image using Google Gemini (Imagen 3 model)
    and save it locally.
    Returns the saved image path.
    """
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"image_{timestamp}.png"
    filepath = os.path.join(save_dir, filename)

    print(f"🎨 Generating image for prompt: {prompt}")

    try:
        model = genai.GenerativeModel("imagen-3.0")
        result = model.generate_images(prompt=prompt)

        if not result.images:
            raise ValueError("No images generated.")

        image_data = result.images[0]._image_bytes

        with open(filepath, "wb") as f:
            f.write(image_data)

        print(f"✅ Image saved at {filepath}")
        return filepath

    except Exception as e:
        print(f"❌ Image generation failed: {e}")
        return ""
