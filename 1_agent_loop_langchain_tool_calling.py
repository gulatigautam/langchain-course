from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "anthropic:claude-sonnet-5-6"

# Tools

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f"   >> Executing get_product_price for {product}")

    prices = {
        "laptop": 123.00,
        "mouse": 14.56,
        "keyboard": 24.50
    }

    return prices.get(product,0)

@tool
def apply_discount(price: float, tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold"""
    print(f"     >>apply discount, price={price} and tier = {tier}")

    discount_percentages = {
        "gold": 20,
        "silver": 10,
        "bronze": 5
    }

    discount_percentage = discount_percentages.get(tier, 0)

    discounted_price = price - (price*(discount_percentage/100))

    return round(discounted_price, 2)

# Agent loop = ReAct loop

@traceable(name="langchain agent loop")
def run_agent(query: str):
    tools = [get_product_price, apply_discount]

    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount
    }

    llm = init_chat_model(MODEL)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Query  ------->>>>>>>  {query}")

    messages = [
        SystemMessage(
            content = (
                "You are a helpful shopping assistant for an e-commerce business. "
                "You have access to a product catalog tool and a discount tool.\n\n"
            )
        ),
        HumanMessage(
            content=query
        )
    ]

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"Iteration ------> {iteration}\n")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        # if no tool calls, this is the Final answer
        if not tool_calls:
            print(f"\nFinal answer: {ai_message.content}")
            return ai_message.content

        # process only the FIRST tool call - force one tool call per iteration in case LLMs
        # return multiple tool calls

        tool_call = tool_calls[0]
        
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"\nTool selected ---->> {tool_name} {tool_call_id} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        observation = tool_to_use.invoke(tool_args)

        print(f"\n Tool result ---->>> {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max Iterations reached without an answer")
    return None



if __name__ == "__main__":
    print("Hello Lanhchain agent (.bind_tools)")
    print()
    result = run_agent("what is price of a laptop after applying gold discount?")