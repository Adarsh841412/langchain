# from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint 
# from dotenv import load_dotenv 
# load_dotenv()
# import os 
# os.environ["HUGGING_FACE_API_KEY"] = os.getenv("HUGGING_FACE_API_KEY")
# print(os.environ["HUGGING_FACE_API_KEY"])

# llm = HuggingFaceEndpoint(
#     repo_id= "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     task="text-generation",
#     huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY")
# )

# model = ChatHuggingFace(llm = llm )

# res = model.invoke("What is the capital of india?")
# print(res.content)


from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os 
load_dotenv()

api_key = os.getenv("HUGGING_FACE_API_KEY")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=api_key
)

chat = ChatHuggingFace(llm=llm)
res = chat.invoke("What is the capital of India?")
print(res.content)