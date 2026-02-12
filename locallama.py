from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain_community.llms import Ollama  # deprecated
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv
import streamlit as st
import os

# loading env variables
load_dotenv()


# checking if LangChain API Key is found from env or not, if found set tracing to TRUE
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpfull assistant. Please response to the user queries : "),
        ("user", "Question: {question}")
    ]
)

# streamlit framework
# creates the heading in the web page
st.title("LangChain Demo With OpenAI API")
input_text = st.text_input("Search the topic you want ?")   #   creates an input box where user can take input

# calling ollama llama3.1 llm
llm = OllamaLLM(model = "llama3.1")    # setting the llama3.1 model 
output_parser = StrOutputParser()   # extract the llm response in form of string
chain = prompt | llm | output_parser    # runnable sequence | make a pipeline where INPUT IS FORMATTED, SENT TO MODEL, PARSED TO STR, RETURN FINAL O/P

# execution of the above chain      BETTER APPROACH
if input_text:
    with st.spinner("Generating response...."):
        response = chain.invoke({"question": input_text})
        st.write(response)


# if input_text:
#     st.write(chain.invoke({"question": input_text}))