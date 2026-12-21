from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

import os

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

loader = TextLoader("cricket.txt", encoding="utf-8")

docs = loader.load()

# print(type(docs))
# print(len(docs))
# print(type(docs[0]))
# print(docs[0])

prompt = PromptTemplate(
  template= "Write the summary for the following poem - \n {poem}",
  input_variables=['poem']
)

parser = StrOutputParser()

chain = prompt | model | parser

summazry = chain.invoke({'poem':docs[0].page_content})

print(summazry)