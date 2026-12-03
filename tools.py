from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from tavily import TavilyClient
from typing import Dict, Any

load_dotenv()  # Load settings such as API keys from the local .env file.


tavily_client = TavilyClient()  # Initialize the Tavily client to interact with the Tavily API.

@tool
def web_search(query: str) -> Dict[str, Any]:
    """
    Tool for searching information on the web.
    """
    return tavily_client.search(query)  # Call the Tavily API to perform the search and return the results.


agent = create_agent(model="gpt-5-nano", tools=[web_search])  # Create an agent that can use the web_search tool.

# Send a message to the agent and collect its response.
response = agent.invoke(
    {"messages": [HumanMessage(content="Give me latest news os the day about Formula 1")]}
)

# Print the full conversation history, including the user's message and the agent's reply.
print(response["messages"][-1].content)  # Print the agent's response to the latest message.


"""
# Expose this function as a tool that a LangChain agent can call.
@tool
def print_document(name: str) -> str:
    #Use this tool to generate a proper document for your student.
    return f"This is document of student - {name}"

# Call the tool directly once to see its output without involving the agent.
print(print_document.invoke({"name": "Ashish"}))

# Create an agent that can use print_document and follows the teacher instructions below.
agent = create_agent(
    model="gpt-5-nano",
    tools=[print_document],  # Make the document tool available to the agent.
    system_prompt=(
        "You are a teacher who has to use your tools to generate right document for your student. "
        "if the student name is not provided, ask for it and then generate the document using "
        "the print_document tool. just print some random information about the student in the "
        "document such as their interests, strengths, and areas for improvement."
    ),  # Tell the agent when to ask for a name and what to include in the document.
)

# Send a message to the agent and collect its response.
response = agent.invoke(
    {"messages": [HumanMessage(content="Hello i am a student and my name is Ashish.")]}
)

# Print the full conversation history, including the user's message and the agent's reply.
print(response["messages"])
"""