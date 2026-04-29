import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

# model
model = ChatGroq(model="llama-3.1-8b-instant")

parser = StrOutputParser()

# -------------------------
# Structured Output
# -------------------------

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(
        description="Give the sentiment of the feedback"
    )

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="""
Classify the sentiment of the following text into positive or negative:
{feedback}

{format_instructions}
""",
    input_variables=["feedback"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

# -------------------------
# Response prompts
# -------------------------

prompt2 = PromptTemplate(
    template="Write an appropriate response for this positive feedback:\n{feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template="Write an appropriate response for this negative feedback:\n{feedback}",
    input_variables=["feedback"]
)

# -------------------------
# FIX: pass feedback + sentiment together
# -------------------------

def enrich_input(x):
    sentiment = classifier_chain.invoke({"feedback": x["feedback"]}).sentiment
    return {
        "feedback": x["feedback"],
        "sentiment": sentiment
    }

# -------------------------
# Branch
# -------------------------

branch = RunnableBranch(

    (lambda x: x["sentiment"] == "positive", prompt2 | model | parser),
    (lambda x: x["sentiment"] == "negative", prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find any sentiment")
)

# -------------------------
# Final chain
# -------------------------

chain = RunnableLambda(enrich_input) | branch

res = chain.invoke({"feedback": "This is a terrible name"})
print(res)




