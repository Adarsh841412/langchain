from dotenv import load_dotenv 
from  langchain_huggingface import HuggingFaceEmbeddings 
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage 
from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_core.prompts import PromptTemplate 
load_dotenv() 
import os 
from langchain_groq import ChatGroq 

api_key = os.getenv('HUGGING_FACE_API_KEY')


pdf_loader = PyPDFLoader(
    file_path="/home/developer/LANGCHAINBYCAMPUSX/smartdocumentassistant/file.pdf"
)

loader_response = pdf_loader.load() 


splitter = RecursiveCharacterTextSplitter(chunk_size = 100,
chunk_overlap=0,)

response = splitter.split_documents(loader_response)


# *  now i will make vector store 

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"token": api_key}
)


# * now i create vector store 

connection = "postgresql+psycopg://langchain:password@localhost:5432/videosummarizer"

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="document_summarizer",
    create_extension=False,
    use_jsonb=True,
    connection=connection

)




docs = [
Document(
    page_content=str(chunk),
    meta_data={"page_id":chunk.metadata["page"]}
)
for chunk in response
]



# vector_store.add_documents(docs,ds=[str(id) for id in range(len(docs))])



# * now i make retriver 
retriver = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})
response = retriver.invoke("what is machine learning")


# *  now i go to augmentation part where i combine my query and response 


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    
)


prompt = PromptTemplate(
    template="""
      you are a hepful assistance.
      Answer only from provided  context.
      If the context is insufficient  just say don't know
      {context}
      Question:{question}

""",
input_variables=['context','question']
)

question = "is the topic of machine learning discussed in the docs if yes explain it ?"
retrived_docs = retriver.invoke(question)

# print(retrived_docs)
# * if you see retrived docs you understand one thing that is it contain multiple documents so i have to make it one 
context_text= "\n\n".join(doc.page_content for doc in retrived_docs)


final_prompt = prompt.invoke({"context":context_text,"question":question})



# * now we talk about geneartion 

final_result = llm.invoke(final_prompt)

print(final_result.content)