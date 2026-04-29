from langchain_core.runnables import RunnableLambda 
from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnableParallel ,RunnableSequence,RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
load_dotenv() 




def word_counter(text):
    return len(text.split())



prompt1 = PromptTemplate(
    template = 'Write a joke about {topic}',
    input_variables=['topic']
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    
)

parser = StrOutputParser() 


# runnable_word_counter = RunnableLambda(word_counter) 
joke_gen_chain = RunnableSequence(prompt1,model,parser)


parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough() ,
    'word_count' :RunnableLambda(word_counter),

})


final_chain = RunnableSequence(joke_gen_chain,parallel_chain)

res = final_chain.invoke({"topic":"bihar"})
print(res)


# runnable_word_counter = RunnableLambda(word_counter) 