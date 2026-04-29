from langchain_text_splitters import CharacterTextSplitter ,RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader,PyPDFLoader

loader = PyPDFLoader("/home/developer/LANGCHAINBYCAMPUSX/LOADERS/essay/essay_on_cow.pdf")
docs = loader.load() 



splitter = RecursiveCharacterTextSplitter(

    chunk_size = 100,
    chunk_overlap=0,
    
  
)


# res1= splitter.split_text(text)
result = splitter.split_documents(docs)

for idx,data in enumerate(result):
    print(idx,data.page_content)
    print() 
    print()
