from dotenv import load_dotenv
import os
from langchain_anthropic import ChatAnthropic
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
#from langchain_tavily import TavilySearch

load_dotenv()

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches the internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)

llm = ChatAnthropic(model_name="claude-sonnet-5-6")
tools = [search]
agent = create_agent(model=llm,tools=tools)


def main():
    print("Hello from langchain-course2!")

    result = agent.invoke(
        {
            "messages":HumanMessage(content="What is the current weather in NYC?")
        }
    )

    print(result)

if __name__ == "__main__":
    main()
