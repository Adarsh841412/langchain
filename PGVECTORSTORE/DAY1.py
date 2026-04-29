from langchain_chroma import Chroma 
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv 
import os 
load_dotenv() 
from langchain_postgres import PGVector
from langchain_core.documents import Document


api_key = os.getenv("HUGGING_FACE_API_KEY")
os.environ["HUGGING_FACE_API_KEY"]=os.getenv("HUGGING_FACE_API_KEY")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"token": api_key}
    
)

connection = "postgresql+psycopg://langchain:password@localhost:5432/langchain"  # Uses psycopg3!
collection_name = "my_docs"  # ek logical group jaha related embeddings/vectors store hote hain (like a table name for vector data).

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
    use_jsonb=True,  # because of this it will store data in binary form 
    create_extension=False
)


# * Document (LangChain) = ek object jo text (page_content) + uska metadata (extra info) ko ek saath store karta hai.


from langchain_core.documents import Document

docs = [
    Document(
        page_content="there are cats in the pond",
        metadata={"id": 1, "location": "pond", "topic": "animals"},
    ),
    Document(
        page_content="ducks are also found in the pond",
        metadata={"id": 2, "location": "pond", "topic": "animals"},
    ),
    Document(
        page_content="fresh apples are available at the market",
        metadata={"id": 3, "location": "market", "topic": "food"},
    ),
    Document(
        page_content="the market also sells fresh oranges",
        metadata={"id": 4, "location": "market", "topic": "food"},
    ),
    Document(
        page_content="the new art exhibit is fascinating",
        metadata={"id": 5, "location": "museum", "topic": "art"},
    ),
    Document(
        page_content="a sculpture exhibit is also at the museum",
        metadata={"id": 6, "location": "museum", "topic": "art"},
    ),
    Document(
        page_content="a new coffee shop opened on Main Street",
        metadata={"id": 7, "location": "Main Street", "topic": "food"},
    ),
    Document(
        page_content="the book club meets at the library",
        metadata={"id": 8, "location": "library", "topic": "reading"},
    ),
    Document(
        page_content="the library hosts a weekly story time for kids",
        metadata={"id": 9, "location": "library", "topic": "reading"},
    ),
    Document(
        page_content="a cooking class for beginners is offered at the community center",
        metadata={"id": 10, "location": "community center", "topic": "classes"},
    ),
]



# vector_store.add_documents(
#     docs,
#     ids=[doc.metadata["id"] for doc in docs]
    
# )  #* ye document ko vector mai store krta hai and hr document ko ek id se bind kr deta hai 




# * get data 


results = vector_store.similarity_search("animal in pond",k=20)



# for data in results:
#     print("id",data.id)
#     print("content",data.page_content)

#     print("________________next content ______________________")


# results = vector_store.similarity_search("",k=10,filter={"id":{"$in":[1,5,2,9]}})

# for data in results:
#     print("id",data.id)
#     print("content",data.page_content)
#     print("________________next content ______________________")


results = vector_store.similarity_search("",k=10)
                                        

for data in results:
    print("id",data.id)
    print("content",data.page_content)
    print("________________next content ______________________")



# * delete 

# vector_store.delete(ids=["3"])


# *update 

# vector_store.add_documents([Document(page_content="i am chota don",metadata={"id":3,"location":"chapra","topic":"what is the benefit of ai"})])
