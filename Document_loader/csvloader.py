from langchain_community.document_loaders import csv_loader

loader = csv_loader(file_path = "test.csv")

docs = loader.load()

print(docs[0].page_content)