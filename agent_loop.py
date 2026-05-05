from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 5
MODEL = "qwen3:1.7b"
#MODEL = "gpt-4-turbo"

@tool
#@traceable(name="get_product_price")
def get_product_price(product_name: str) -> float:
    """Get the price of a product using the product name."""
    # In a real implementation, this would query a database or an API.
    prices = {
        "laptop": 999,
        "smartphone": 499,
        "headphones": 199
    }
    result = prices.get(product_name, "Product not found.")
    
    return result

@tool
#@traceable(name="apply_discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount to the price based on the discount tier and get the final price."""
    if discount_tier == "gold":
        discount_percentage = 20
    elif discount_tier == "silver":
        discount_percentage = 10
    elif discount_tier == "bronze":
        discount_percentage = 5
    else:
        discount_percentage = 0
        
    return price * (1 - discount_percentage / 100)

@traceable(name="langchain-agent-loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    #llm = init_chat_model(f"openai:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)
    print("Initial Question:", question)
    print("="*60)
    
    messages = [
            SystemMessage(content=("You are a helpful shopping assistant." \
        "You have access to a product catalog tool and a discount tool." \
        "STRICT RULES - you MUST follow these exactly:" \
        "1. NEVER guess or assume any product price. You MUST use the get_product_price tool to get the price." \
        "2. ALWAYS use the apply_discount tool to calculate the discounted price. NEVER calculate it"\
        "3. if the user doesn't specify the discount tier, don't assume it and ask for clarification."\
        "4. the discount percentage is not required in the input if the discount tier is provided."\
        "5. the original price of the product can be determined by calling the get_product_price tool with the product name as input."
        )
            ),
            HumanMessage(content=question)
    ]

    for i in range(1,MAX_ITERATIONS+1):
        print(f"--- Iteration {i} ---")
        response = llm_with_tools.invoke(messages)
        print("Agent Response:", response.content)
        tool_calls = response.tool_calls
        if not tool_calls:
            print("Agent's Final Response:", response.content)
            return response.content
        
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
        print(f"Tool Call: {tool_name} with args {tool_args}")

        tool_to_call = tools_dict.get(tool_name)
        if not tool_to_call:
            print(f"Error: Tool {tool_name} not found.")
            raise ValueError("Error: Tool not found.")
        
        observation = tool_to_call.invoke(tool_args)
        print(f"Observation from tool call: {observation}")
        messages.append(response)
        messages.append(ToolMessage(content=observation, tool_call_id=tool_call_id))
        print("="*60)

if __name__ == "__main__":
    print("Hello from ai-react-agent! (.bind_tools)")
    print()
    result = run_agent("What is the price of a laptop after applying the gold discount tier?")
    print("Final Result:", result)