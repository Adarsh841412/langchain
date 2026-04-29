from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,  
    
)

loader = PyPDFLoader("/home/developer/LANGCHAINBYCAMPUSX/LOADERS/essay_on_cow.pdf")

docs = loader.lazy_load() 

print(docs[0])



