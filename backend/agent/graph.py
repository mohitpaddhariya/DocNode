from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from services.tools import retrieve_documents
from core.config import settings

# 1. Initialize the LLM pointing to the Modal vLLM endpoint
llm = ChatOpenAI(
    base_url=settings.VLLM_BASE_URL,
    api_key=settings.OPENAI_API_KEY,
    model="gemma4-31b", # Model name defined in deploy_gemma4.py
    temperature=0.0
)

# 2. List of tools the agent can use
tools = [retrieve_documents]

# 3. Setup memory for conversation threading
memory = MemorySaver()

# 4. Create the ReAct agent graph
agent_executor = create_react_agent(
    model=llm, 
    tools=tools, 
    checkpointer=memory
)
