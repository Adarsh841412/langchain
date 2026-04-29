import os
from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()
api_key = os.getenv('HUGGING_FACE_API_KEY')




prompt1 = PromptTemplate(
    template="create a short notes for following text \n {text}",
input_variables=['text']
)



prompt2 = PromptTemplate(
    template="create a 5 short questoin for given notes \n {text}",
    input_variables=["text"]
)


prompt3 = PromptTemplate(
    template="merge the provided  notes and quiz into a single document \n ->notes {notes} and quiz -> {quiz}",
    input_variables=["notes","quiz"]
)



# * here i create parser

parser = StrOutputParser()



# *grok model 
model1 = ChatGroq(
      model="llama-3.1-8b-instant"
)

# *  hugging face model 

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=api_key
)

model2  = ChatHuggingFace(llm=llm)






# *  now for making paraller chain we need one thing that is runnable paralle 

from langchain_core.runnables import RunnableParallel # iske help se aap ek time ek hi time par multiple chains / functions run karne ke liye


# * here i create parallel chain 

parallel_chain = RunnableParallel({
    'notes':prompt1 | model1 |parser ,
    'quiz':prompt2|model2|parser  
})


# * here i write logic for merging this 

merge_chain = prompt3 | model1 | parser 

chain = parallel_chain | merge_chain 


text = """ All matter in the universe is made up of atoms — the smallest units of an element that retain its chemical properties. An atom consists of three subatomic particles: protons (positively charged), neutrons (neutral), and electrons (negatively charged). Protons and neutrons are found in the nucleus of the atom, while electrons orbit the nucleus in energy levels or shells.
The atomic number of an element equals the number of protons in its nucleus and defines the identity of the element. The mass number is the total number of protons and neutrons. Elements are organized in the Periodic Table, arranged in order of increasing atomic number. Elements in the same vertical column (group) share similar chemical properties because they have the same number of valence electrons.
Atoms bond together to form molecules through chemical bonds. There are three primary types:

Ionic bonds form when one atom transfers electrons to another, creating oppositely charged ions that attract each other (e.g., NaCl — table salt).
Covalent bonds form when atoms share electrons (e.g., H₂O, CO₂).
Hydrogen bonds are weaker interactions that occur between a hydrogen atom and an electronegative atom like oxygen or nitrogen. These are crucial in stabilizing the structure of DNA and proteins.

Chemical reactions involve the breaking and forming of bonds. The Law of Conservation of Mass states that matter is neither created nor destroyed in a chemical reaction — the total mass of reactants equals the total mass of products. Reactions can be classified as synthesis, decomposition, single displacement, double displacement, or combustion reactions. Acids release H⁺ ions in solution and have a pH below 7, while bases release OH⁻ ions and have a pH above 7. A pH of 7 is neutral."""

result = chain.invoke({"text":text}) 
# print(result)

chain.get_graph().print_ascii()























# chain1  = prompt | model1 | parser
# chain2 = prompt | model2 | parser 

# res1  = chain1.invoke({"creates notes":"create notes for this prompt"})
# # res2 = chain2.invoke("create quiz")
# print(res1)