from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver

# Load environment variables, such as the model provider's API key, from .env.
load_dotenv()  # Load settings such as API keys from the local .env file.

# Create an agent that stores conversation checkpoints in memory while this process runs.
agent = create_agent(model="gpt-5-nano",checkpointer=InMemorySaver())  # Create an agent that can use in-memory checkpointing to remember conversation history.

# Reuse this thread ID in both calls so the agent can access the same conversation history.
config = {"configurable": {"thread_id": "thread-1"}}  # Configuration for the agent, specifying a thread ID for conversation context.

# Tell the agent a preference and print its latest reply.
response = agent.invoke(
    {"messages": [HumanMessage(content="My favorite sport is Formula 1.")]},
   config=config  # Pass the configuration to the agent to maintain context across messages.
)
print(response["messages"][-1].content)  # Print the agent's response to the latest message.

# Ask about the preference in the same thread to check that it was remembered.
response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favorite sport?")]},
    config=config  # Pass the configuration to the agent to maintain context across messages.
)
print(response["messages"][-1].content)  # Print the agent's response to the latest message.
    