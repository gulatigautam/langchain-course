from dotenv import load_dotenv

load_dotenv()

from anthropic import Anthropic
from langsmith import traceable

MAX_ITERATIONS = 10
MAX_TOKENS = 16000
MODEL = "claude-sonnet-5-6"

SYSTEM_PROMPT = (
    "You are a helpful shopping assistant for an e-commerce business. "
    "You have access to a product catalog tool and a discount tool."
)

# reads ANTHROPIC_API_KEY from the environment
client = Anthropic()

# Tools - plain python functions, no @tool decorator

@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    print(f"   >> Executing get_product_price for {product}")

    prices = {
        "laptop": 123.00,
        "mouse": 14.56,
        "keyboard": 24.50
    }

    return prices.get(product, 0)

@traceable(run_type="tool")
def apply_discount(price: float, tier: str) -> float:
    print(f"   >> Executing apply_discount, price={price} and tier={tier}")

    discount_percentages = {
        "gold": 20,
        "silver": 10,
        "bronze": 5
    }

    discount_percentage = discount_percentages.get(tier, 0)

    discounted_price = price - (price*(discount_percentage/100))

    return round(discounted_price, 2)

# Tool schemas - langchain's @tool generated these from the signature and docstring,
# here we write them by hand. This is all the LLM ever sees of our tools.

TOOLS = [
    {
        "name": "get_product_price",
        "description": "Look up the price of a product in the catalog",
        "input_schema": {
            "type": "object",
            "properties": {
                "product": {"type": "string"}
            },
            "required": ["product"]
        }
    },
    {
        "name": "apply_discount",
        "description": (
            "Apply a discount tier to a price and return the final price. "
            "Available tiers: bronze, silver, gold"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "tier": {"type": "string"}
            },
            "required": ["price", "tier"]
        }
    }
]

# Maps the tool name returned by the LLM to the function we run

TOOLS_DICT = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

@traceable(name="anthropic chat", run_type="llm")
def call_llm(messages: list):
    return client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,  # a top-level param, not a message in the list
        tools=TOOLS,
        # at most one tool call per response. The API rejects the next request if any
        # tool_use block has no matching tool_result, so we can't just ignore extra calls
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        messages=messages
    )

# Agent loop = ReAct loop

@traceable(name="anthropic sdk agent loop")
def run_agent(query: str):
    print(f"Query  ------->>>>>>>  {query}")

    messages = [
        {"role": "user", "content": query}
    ]

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\nIteration ------> {iteration}")

        response = call_llm(messages)

        # response.content is a list of blocks: text, tool_use, thinking...

        # if the LLM didn't stop to call a tool, there is nothing left to run
        if response.stop_reason != "tool_use":
            if response.stop_reason != "end_turn":
                print(f"WARNING: stopped early, stop_reason={response.stop_reason}")

            answer = "".join(block.text for block in response.content if block.type == "text")
            print(f"\nFinal answer: {answer}")
            return answer

        tool_call = next(block for block in response.content if block.type == "tool_use")

        print(f"\nTool selected ---->> {tool_call.name} {tool_call.id} with args {tool_call.input}")

        tool_to_use = TOOLS_DICT[tool_call.name]
        observation = tool_to_use(**tool_call.input)

        print(f"\nTool result ---->>> {observation}")

        # send back the full content (not just the text), so the tool_use block is in the history
        messages.append({"role": "assistant", "content": response.content})

        # there is no "tool" role - tool results go back in a user message
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": str(observation)
                }
            ]
        })

    print("ERROR: Max Iterations reached without an answer")
    return None


if __name__ == "__main__":
    print("Hello Anthropic SDK agent (raw tool calling)")
    print()
    result = run_agent("what is price of a laptop after applying gold discount?")
