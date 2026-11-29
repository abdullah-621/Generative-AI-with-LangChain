from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

# model = ChatGoogleGenerativeAI(
#     model="gemini-3.8-flash",
#     temperature=0.5
# )

os.environ["HF_HOME"] = "D:/huggingface_cache"

# Load Hugging Face Model
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=150
    )
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

topic = input("Enter you topic : ")

prompt = PromptTemplate(
  template="Generate 5 interesting facts about {topic}",
  input_variables=['topic']
)

chain = prompt | model | parser

result = chain.invoke({'topic' : topic})

print(result)

chain.get_graph().print_ascii()



