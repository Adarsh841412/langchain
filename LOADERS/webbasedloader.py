from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader,PyPDFLoader,WebBaseLoader
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,  
    
)

url = "https://www.flipkart.com/bersache-premium-sports-walking-gym-cricket-trending-running-shoes-men-s-men/p/itmd2bcfb40b5063?pid=SHOHKMUNFQZSG6QK&lid=LSTSHOHKMUNFQZSG6QK67V0ZU&marketplace=FLIPKART&store=osp%2Fcil%2F1cu&srno=b_1_38&otracker=browse&fm=organic&iid=en_M1NTS03drFKel_7DpVIdIM4IBeMzpMy0tmPJ8LaCyWJyNku72Ne2Suo89DGqOOI_NQBPyuzU9GiajU0opo6-tLKOndiGZNHUCUW0-OaXIzY%3D&ppt=browse&ppn=browse&ov_redirect=true"

loader = WebBaseLoader(url)

docs = loader.load() 
print(docs[0].page_content)