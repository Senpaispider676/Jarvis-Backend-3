from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_react_agent, AgentExecutor
from dotenv import load_dotenv
from Jarvis_google_search import google_search, get_current_datetime
from jarvis_get_whether import get_weather
from Jarvis_window_CTRL import open_app, close_app, folder_file
from Jarvis_file_opner import Play_file
from langchain import hub
from keyboard_mouse_CTRL import (
    move_cursor_tool,
    mouse_click_tool,
    scroll_cursor_tool,
    type_text_tool,
    press_key_tool,
    press_hotkey_tool,
    control_volume_tool,
    swipe_gesture_tool,
    go_to_desktop_tool,
)
from livekit.agents import function_tool, tts  # ✅ updated
import google.generativeai as genai
import os
from PIL import Image
import io
import base64

load_dotenv()

# ✅ Google API setup
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

@function_tool(
    name="thinking_capability",
    description="Jarvis reasoning, action, and image generation capability using Gemini."
)
async def thinking_capability(query: str) -> dict:
    """
    Handles all reasoning + image generation for Jarvis.
    """

    # 🔍 Check if user asked for image generation
    if "generate image" in query.lower() or "make image" in query.lower() or "draw" in query.lower():
        try:
            # Use Gemini Flash for image generation
            model = genai.GenerativeModel("gemini-1.5-flash")

            # 🖼 Generate the image
            response = model.generate_image(prompt=query)
            image_data = response.images[0]  # get first image

            # Save it to local folder
            img_bytes = base64.b64decode(image_data.base64_data)
            image = Image.open(io.BytesIO(img_bytes))

            # Save at high resolution
            image_path = os.path.join(os.getcwd(), "generated_image.png")
            image.save(image_path)

            # 🔊 Speak result
            await tts.speak_text("Image generated and saved successfully at your Jarvis folder.")

            # Return result for LiveKit UI display
            return {"result": "Image generated successfully", "path": image_path}

        except Exception as e:
            await tts.speak_text("Image generation failed due to an error.")
            return {"error": f"Image generation failed: {str(e)}"}

    # 🧠 Normal reasoning (when not generating images)
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
    prompt = hub.pull("hwchase17/react")

    tools = [
    google_search,
    get_current_datetime,
    get_weather,
    open_app,
    close_app,
    folder_file,
    Play_file,
    move_cursor_tool,
    mouse_click_tool,
    scroll_cursor_tool,
    type_text_tool,
    press_key_tool,
    press_hotkey_tool,
    control_volume_tool,
    swipe_gesture_tool,
    go_to_desktop_tool,
]


    agent = create_react_agent(
        llm=model,
        tools=tools,
        prompt=prompt
    )

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )

    try:
        result = await executor.ainvoke({"input": query})
        return result
    except Exception as e:
        return {"error": f"Agent execution failed: {str(e)}"}
