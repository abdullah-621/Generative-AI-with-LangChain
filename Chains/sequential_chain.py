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
        max_new_tokens=150,
        return_full_text=False
    )
)

model = ChatHuggingFace(llm=llm)

topic = input("Enter topic : ")

prompt1 = PromptTemplate(
  template="Generate a detailed report on {topic}",
  input_variables=['topic']
)

prompt2 = PromptTemplate(
  template="Generate a 5 pointer summary from the following text \n {text}",
  input_variables=['text']
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic':topic})

print(result)

chain.get_graph().print_ascii()

# # First chain
# chain1 = prompt1 | model | parser

# report = chain1.invoke({"topic": topic})

# print("\n========== GENERATED REPORT ==========")
# print(report)


# # Second chain
# chain2 = prompt2 | model | parser

# summary = chain2.invoke({"text": report})

# print("\n========== GENERATED SUMMARY ==========")
# print(summary)