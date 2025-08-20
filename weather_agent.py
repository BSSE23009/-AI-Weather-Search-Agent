import streamlit as st
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_openai import ChatOpenAI
import requests
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from dotenv import load_dotenv


load_dotenv()

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
search_tool = DuckDuckGoSearchRun()



@tool
def get_weather(location: str):
    """
    Fetch current weather for a location given as 'lat,lon'
    Example: '24.8607,67.0011'
    """
    lat, lon = location.split(",")
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat.strip()}&longitude={lon.strip()}&current_weather=true"
    response = requests.get(url).json()
    return response


@tool
def get_coordinates(location: str):
    """
    Convert a place name into latitude & longitude using OpenStreetMap Nominatim API.
    """
    url = f"https://nominatim.openstreetmap.org/search?format=json&q={location}"
    response = requests.get(url, headers={"User-Agent": "ai-agent"}).json()
    
    if not response:
        return {"error": f"Could not find coordinates for {location}"}
    
    lat = response[0]["lat"]
    lon = response[0]["lon"]
    return {"latitude": lat, "longitude": lon}



# Pull standard ReAct prompt from LangChain Hub
my_prompt = hub.pull("hwchase17/react")

# Create ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather, get_coordinates],
    prompt=my_prompt
)

# Executor
Agent_execute = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather, get_coordinates],
    verbose=True
)



st.set_page_config(page_title="Weather + Search Agent", page_icon="🌤", layout="centered")

st.title("🤖 AI Weather & Search Agent")
st.markdown("Ask me about the **weather** (by city name or coordinates) or use me for **search queries**!")

# Input box
user_input = st.text_input(
    "💬 Enter your query:",
    placeholder="Examples: 'Weather in Karachi' or 'Weather at 33.6844, 73.0479'"
)

# Run agent when user submits
if st.button("Run Agent"):
    if user_input.strip():
        with st.spinner("Thinking... 🔍"):
            try:
                result = Agent_execute.invoke({"input": user_input})
                st.success("✅ Agent Response")
                st.write(result["output"])
            except Exception as e:
                st.error(f"⚠️ Error: {e}")
    else:
        st.warning("⚠️ Please enter a query first.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align:center;'>AI Agent created by <b>Manan Ch</b> </p>", unsafe_allow_html=True)
