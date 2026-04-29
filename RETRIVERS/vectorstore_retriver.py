from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpoint 
from dotenv import load_dotenv 
from langchain_core.documents import Document
from langchain_postgres import PGVector

load_dotenv()
import os 
api_key=os.getenv('HUGGING_FACE_API_KEY')


# * step1 create embeddng model 

embeddings= HuggingFaceEmbeddings(
     model_name="sentence-transformers/all-MiniLM-L6-v2",
     model_kwargs={"token":api_key}
)


# * step2 create vector store 

connection = "postgresql+psycopg://langchain:password@localhost:5432/vectorstore" 

vector_store = PGVector(
    embeddings=embeddings,
    collection_name ="my_vector",
    connection=connection,
    use_jsonb=True,
    create_extension=False 


)

# * docs creation 

docs = [
    Document(page_content="Langchain helps devloper build llm application easily"),
    Document(page_content="Chroma is a vector database optimized for llm based search"),
    Document(page_content="Embeddings convert text into higher dimensional vector"),
    Document(page_content="OpenAI provides powerful embedding models "),
]

# # vector_store.add_documents(docs,ids=[i for i in range(len(docs))])


# * now  with the help of vector store we create retriver 

retriver = vector_store.as_retriever(search_kwargs={"k":2})  #*  it will return top k result 

query = "What is chroma used for "

results = retriver.invoke(query)


# for i,data in enumerate(results):
#     print(f"\n ----- Result {i+1}----")
#     print(data.page_content)



# * but here one question arise that is the thing that i get from retriver i also get by similiarity_search the why it's required ?
# print(vector_store.similarity_search(query,k=2))
    #  * resson 1 

    #   *Ans --> by using similarity_search ye kisi ke algo ka use krta hai internally and output de deta hai , but when it comes to retriver isme aap jo caho wo searchign alog use kr skte ho 
 












# #  * searching on the based of strategy 

# # * A)  mmr 

# from langchain_community.vectorstores import FAISS    # it is vector store from fb 

# # * so here i create vector stores
# vectorstore = FAISS.from_documents(
#     documents = docs,
#     embedding=embeddings 
# )

# # * enable mmr in retriver 

# retriver = vectorstore.as_retriever(search_type="mmr",search_kwargs={"k":3,"lambda_mult":1})  # k= top k values and lambda_mult = relevance-diversity balance (1 pr ye normal behave krta hai but value 0 kroge or 0.5 to diverse result milenge)


# query = "What is langchain"
# results = retriver.invoke(query)

# for i ,doc in enumerate(results):
#     print(f"\n---- Result {i+1}---")
#     print(doc.page_content)




# * B) # multi query retriver 


all_docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
    Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
    Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
    Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
    Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
] 


from langchain_community.vectorstores import FAISS    # it is vector store from fb 
from langchain_groq import ChatGroq 
# * so here i create vector stores
vectorstore = FAISS.from_documents(
    documents = docs,
    embedding=embeddings 
)


# * now i use both retriver normal and this one to know exact what is the diffrence 


# * create simple retriver 

similarity_retriver = vectorstore.as_retriever(search_type="similarity",search_kwars={"k":5})


res = similarity_retriver.invoke(query)
print(res)

# * create multiquery retriver 

from langchain_classic.retrievers.multi_query import MultiQueryRetriever

mulitquery_retriver = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k":5}),
    llm=ChatGroq(model='llama-3.1-8b-instant')
)

query = "what is chroma user for ?"



# *  now i retrive reuslt from both of my reticer 

similarity_retriver = similarity_retriver.invoke(query)
multiquery_retriver = mulitquery_retriver.invoke(query)


for i ,doc in enumerate(similarity_retriver):
    print(f"\n---- Result  of multiquery retriver {i+1}---")
    print(doc.page_content)



print()
print() 
print() 
print() 
print() 
print()


for i ,doc in enumerate(multiquery_retriver):
    print(f"\n---- Result  of simple retriver {i+1}---")
    print(doc.page_content)

