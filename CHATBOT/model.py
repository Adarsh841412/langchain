from dotenv import load_dotenv 
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
import os 
api_key = os.getenv('HUGGING_FACE_API_KEY')

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-Coder-Next",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    provider="auto",  # let Hugging Face choose the best provider for you
    huggingfacehub_api_token=api_key
    
)

model = ChatHuggingFace(llm=llm)
