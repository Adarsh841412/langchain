from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate
loader = TextLoader('/home/developer/LANGCHAINBYCAMPUSX/LOADERS/cow.txt',encoding='utf-8')

docs = loader.load()
print(type(docs))


load_dotenv()
parser = StrOutputParser() 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,  
    
)

prompt = PromptTemplate(template = "describe this {docs} in brief in 100 words",
                        input_variables=['docs'])

chain = prompt | model | parser 

res = chain.invoke({"docs":docs})
# print(res)

print(docs)