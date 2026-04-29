from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader,PyPDFLoader,DirectoryLoader,CSVLoader
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,  
    
)

loader = CSVLoader(file_path="/home/developer/LANGCHAINBYCAMPUSX/LOADERS/sample_1200_rows.csv")

res = loader.load() 
print(res[500])