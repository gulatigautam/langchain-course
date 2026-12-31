import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_anthropic import ChatAnthropic
from langchain_voyageai import VoyageAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

load_dotenv()

print("Initializing components.....")

embeddings = VoyageAIEmbeddings(
        voyage_api_key=os.environ.get("VOYAGE_API_KEY"),
        model="voyage-4-lite",
    )

llm = ChatAnthropic(model="claude-sonnet-5-6",
                    anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"))

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    
    {context}
    
    Question: {question}
    

    Provide a detailed answer:"""
)

def format_docs(docs):
    """Format retrieved docs into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# Implementation 1 - without LCEL
def retrieval_chain_without_lcel(query: str):
    """ manually retreive docs, format them and generate a response"""

    # step 1 retrueve relevant docs from vector db
    docs = retriever.invoke(query)

    #step 2 format docs into context string
    context = format_docs(docs)

    #step 3 formmat the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    #step 4 invole LLm with formatted messages
    response = llm.invoke(messages)

    #step 5 return content
    return response.content


# Implementation 2 - WITH LCEL
def create_retrieval_chain_with_lcel():
    """ 
    Create a retreival chain using LCEL
    Returns a chain that can be invoked later
    """
    retreival_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retreival_chain


if __name__ == "__main__":
    print("RETRIEVING....")

    query = "What is Pinecone in machine learning?"

    # Option 1 - without LCEL

    # print("\n" + "*" * 70)
    # print("Without LCEL")
    # result_without_lcel = retrieval_chain_without_lcel(query)
    # print("\n Answer:    ")
    # print(result_without_lcel)

    # Option 2 - with LCEL
    
    print("\n" + "*" * 70)
    print("With LCEL")
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcl = chain_with_lcel.invoke({"question": query})
    print("\n Answer:    ")
    print(result_with_lcl)