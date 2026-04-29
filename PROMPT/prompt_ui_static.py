from langchain_groq import ChatGroq 
import streamlit as st 

from dotenv import load_dotenv 
load_dotenv() 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    # max_tokens=10
    
)

st.header("Research Tool ")
user_input=st.text_input("Enter your prompt")


if st.button("Summarize"):
    st.text("Some random text ")
    result = model.invoke(user_input)   
    st.write(result.content)



# * streamlit run prompt_ui.py -----> use this code to run streamlit . isse streamlit behind the seen ek server create krega uspe ham kuch krenge
