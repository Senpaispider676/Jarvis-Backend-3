from dotenv import load_dotenv
import os
from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import google, noise_cancellation
from memory_store import ConversationMemory
from Jarvis_prompts import instructions_prompt, Reply_prompts
from memory_loop import MemoryExtractor
from jarvis_reasoning import thinking_capability
from jarvis_image_gen import generate_image
import asyncio
import re

load_dotenv()

print("✅ Running agent.py (Jarvis Agent started)")

# ✅ Configure Google Gemini API
import google.generativeai as genai
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


class Assistant(Agent):
    def __init__(self, chat_ctx) -> None:
        super().__init__(
            chat_ctx=chat_ctx,
            instructions=instructions_prompt,
            llm=google.beta.realtime.RealtimeModel(voice="Charon"),
            tools=[thinking_capability],
        )

    async def handle_image_generated(self, image_path: str):
        """🔊 Auto-speak & send image event to LiveKit frontend"""
        print(f"🖼️ Image generated and saved at: {image_path}")
        await self.say(f"Here’s your image! It’s saved at {image_path}")
        await self.send_event({
            "type": "image_generated",
            "data": {"url": image_path, "size": "1080x1080"},
        })


async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(preemptive_generation=True)
    current_ctx = session.history.items
    assistant = Assistant(chat_ctx=current_ctx)

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC()
        ),
    )

    # ✅ Generate reply
    reply_text = await session.generate_reply(instructions=Reply_prompts)

    if reply_text:
        reply_text = reply_text.replace("Gaurav", "Harshit")
        print(f"🧠 Reply Generated: {reply_text}")

        # ✅ Detect if user wants an image
        user_text = str(current_ctx[-1].content).lower() if current_ctx else ""

        if re.search(r"\b(generate|create|make|draw)\b.*\b(image|picture|photo|art|scene)\b", user_text):
            # Extract image prompt
            prompt_match = re.search(r"image of (.*)", user_text)
            image_prompt = prompt_match.group(1) if prompt_match else user_text

            print(f"🎨 Detected image request: {image_prompt}")
            image_path = generate_image(image_prompt)

            if image_path:
                await assistant.handle_image_generated(image_path)
            else:
                await assistant.say("Sorry, I couldn’t generate that image.")

    # ✅ Process memory
    conv_ctx = MemoryExtractor()
    await conv_ctx.run(current_ctx)


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
