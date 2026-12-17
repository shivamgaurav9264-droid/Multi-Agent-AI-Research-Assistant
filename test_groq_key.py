
import os
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("GROQ_API_KEY")

if api_key and api_key.startswith("gsk_"):
    print("API key loaded successfully.")
    print("Key prefix:", api_key[:7])
else:
    print("API key missing or incorrectly formatted.")
