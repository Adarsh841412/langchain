from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader,PyPDFLoader,DirectoryLoader
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,  
    
)

loader = DirectoryLoader(
    path = '/home/developer/LANGCHAINBYCAMPUSX/LOADERS/essay',
    glob='*.pdf',
    loader_cls=PyPDFLoader

)


res = loader.load() 
print(res[0].metadata)
print(res[0].page_content)