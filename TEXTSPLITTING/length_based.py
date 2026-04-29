from langchain_text_splitters import CharacterTextSplitter 
from langchain_community.document_loaders import TextLoader,PyPDFLoader

loader = PyPDFLoader("/home/developer/LANGCHAINBYCAMPUSX/LOADERS/essay/essay_on_cow.pdf")
docs = loader.load() 



splitter = CharacterTextSplitter(

    chunk_size = 300,
    chunk_overlap=100,
    separator='\n'
)

# result = splitter.split_text(docs[0].page_content)

# print(len(result))


# * hme pata hai ki pypdf loader ek document return krta hai 

# print(docs)

result = splitter.split_documents(docs)

for idx,data in enumerate(result):
    print(idx,data.page_content)
    print() 
    print()
