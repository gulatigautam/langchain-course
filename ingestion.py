import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader # 1. load the text
from langchain_text_splitters import CharacterTextSplitter # 2. text chunking of loaded text from 1.
from langchain_voyageai import VoyageAIEmbeddings # 3. embed the chunks of text from 2 into vectors
from langchain_pinecone import PineconeVectorStore # 4. stored the vectors from 3
import warnings


load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")

    # 1.
    print("STEP 1 - LOADING")

    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )

    document = loader.load()

    # 2.
    print("STEP 2 - SPLITTING/CHUNKING")

    text_splitter = CharacterTextSplitter(# 1.
        chunk_size=1000,
        chunk_overlap=0
    )
    texts = text_splitter.split_documents(document)

# 3.
print("STEP 3 - EMBEDDING")

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="Failed to load the tokenizer for",
        category=UserWarning,
    )
    embeddings = VoyageAIEmbeddings(
        voyage_api_key=os.environ.get("VOYAGE_API_KEY"),
        model="voyage-4-lite",
    )

# 4.
    print("STEP 4 - ADDING TO VECTOR DB")
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )

    print("FINISH!!")