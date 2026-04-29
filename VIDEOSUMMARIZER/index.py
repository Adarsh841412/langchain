from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
import uuid

# * text splitter 

from langchain_text_splitters import CharacterTextSplitter ,RecursiveCharacterTextSplitter
import os

load_dotenv()
api_key = os.getenv("HUGGING_FACE_API_KEY")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"token": api_key}
)



# # * step1 we are doing indexing 


#   *a of step1 , wheere i generate transcript 

video_id = "n17RCiV5xpA"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id,languages=["hi","en"])

    # * now i join all the text with only text not timestamp 

    transcipt = " ".join(chunk.text for chunk in transcript_list)
   
except TranscriptsDisabled:
    print("No captions available for this video")



# # * b of step1  now we split this text into chunks 

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


response = splitter.split_text(transcipt)

# print(response)
# # * c of step1 now i store it in a vector store 


connection = "postgresql+psycopg://langchain:password@localhost:5432/videosummarizer"

vectorstore = PGVector(
    embeddings=embeddings,
    collection_name="video",
    connection=connection,
    use_jsonb=True,
    create_extension=False
)


docs = [
    Document(
        page_content=chunk,
        metadata={"video_id": video_id}
    )
    for chunk in response
]

# print(docs)
vectorstore.add_documents(docs,ids=[str(id) for id in range(len(docs))])
print(vectorstore.similarity_search("is topic of view discussed",k=1))

# * now indexing is done 






# * now we go to step 2 that is retriver, that gives me best vector accordnig to my query 
# * as we know retriever ko input mai ek query milti and output mai ek list of document


retriver = vectorstore.as_retriever(search_type="similarity",search_kwargs={"k":4})
res = retriver.invoke("what is machine learning")



# * step 3 Now we go to augmentation part that combine , Query and  res together and give it to llm 

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
  
    
)



prompt = PromptTemplate(
    template="""
      you are a hepful assistance.
      Answer only from provided transcript context.
      If the context is insufficient  just say don't know
      {context}
      Questoin:{question}

""",
input_variables=['context','question']

)
print("Docs count:", len(docs))

result = vectorstore.add_documents(
    docs,
    ids=[str(uuid.uuid4()) for _ in docs]
)
print("Inserted ids:", result)

print(vectorstore.similarity_search("machine learning", k=2))





question = "is the topic of view discussed in this video ? if yes then what was discussed describe in 500 words that is in video "
retrived_docs = retriver.invoke(question)

# print(retrived_docs)
# * if you see retrived docs you understand one thing that is it contain multiple documents so i have to make it one 
context_text= "\n\n".join(doc.page_content for doc in retrived_docs)
final_prompt = prompt.invoke({"context":context_text,"question":question})



# * step 4 geneartion 


answer = llm.invoke(final_prompt)
# print(answer.content)




# *  now we convert it into chain 

# *  now visulaize your architecture and make chain 
