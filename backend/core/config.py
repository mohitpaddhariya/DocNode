import os

class Settings:
    # URL to your deployed Gemma 4 on Modal
    VLLM_BASE_URL: str = os.environ.get(
        "VLLM_BASE_URL", 
        "https://mohit-paddhariya--gemma4-31b-vllm-serve.modal.run/v1"
    )
    # Dummy API key since Modal deployment doesn't strictly need auth yet, but OpenAI SDK requires it
    OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "dummy-key")
    
    # Path to store the local vector database
    CHROMA_PERSIST_DIR: str = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")

settings = Settings()
