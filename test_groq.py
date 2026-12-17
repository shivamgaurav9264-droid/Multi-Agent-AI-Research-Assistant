
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")
else:
    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "user",
                    "content": "Explain RAG in two simple sentences."
                }
            ],
            max_completion_tokens=150
        )

        print("\nGroq connection successful!")
        print(response.choices[0].message.content)

    except Exception as error:
        print("Connection failed:", error)
