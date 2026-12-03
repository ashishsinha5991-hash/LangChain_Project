from dotenv import load_dotenv
from langchain.chat_models.base import init_chat_model
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage, AIMessage


load_dotenv()  # Load environment variables from .env file

model = init_chat_model(model="gpt-5-nano", temperature=0.1)  # Initialize the chat model, temperature controls randomness in responses with being 0 for deterministic responses and 1 for more random responses

"""
# Example: send a prompt directly to the model and print its response
response = model.invoke("Who is Max Verstappen? And tell me 3 very interesting facts about him.")  # Invoke the model with a prompt
print(response.content)  # Print the model's response
"""


agent = create_agent(model=model)  # Create an agent with the initialized model

"""
# Ask the agent for Argentina's capital, then print the latest message in its conversation.

agent_response = agent.invoke(
    {"messages":[HumanMessage(content="What is capital of Argentina?")]}    
)
print(agent_response["messages"][-1].content)  # Print the agent's response
"""

"""
# Provide the agent with a conversation history, then ask for a brief follow-up about Buenos Aires.
agent_response = agent.invoke(
    {"messages":[HumanMessage(content="What is capital of Argentina?"),
                 AIMessage(content="The capital of Argentina is Buenos Aires."),
                 HumanMessage(content="Tell me more about it in 50 words maximum")]}    
)
print(agent_response["messages"][-1].content)  # Print the agent's response
"""

# Stream the agent's response to the follow-up question and print each text chunk as it arrives.
for token,metadata in agent.stream(
    {"messages":[HumanMessage(content="What is capital of Argentina?"),
                     AIMessage(content="The capital of Argentina is Buenos Aires."),
                     HumanMessage(content="Tell me more about it in 50 words maximum")]},
    stream_mode="messages",
):
    if token.content:
        print(token.content, end="", flush=True)  # Print each token as it is received