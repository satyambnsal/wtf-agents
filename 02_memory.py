import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
import urllib.error
import urllib.request

from langchain.tools import tool
"""
Hello Satyam
"""


load_dotenv(".env.local")

model = ChatBedrockConverse(
  model="amazon.nova-lite-v1:0",
  region_name=os.getenv("AWS_REGION"),
  aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
  aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

mistral_magistral_model = ChatBedrockConverse(
  model="mistral.magistral-small-2509",
  region_name=os.getenv("AWS_REGION"),
  aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
  aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

def get_weather(city: str) -> str:
  """Get the weather for a city."""
  return f"It's always sunny in {city}"

@tool
def fetch_text_from_url(url: str) -> str:
  """
  Fetch the document from a URL
  """

  req = urllib.request.Request(
    url,
    headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
  )

  try:
    with urllib.request.urlopen(req, timeout=120) as resp:
      raw = resp.read()
  except urllib.error.URLError as e:
    return f"Fetch failed: {e}"
  text = raw.decode("utf-8", errors="replace")
#   text = "Hello Satyam"
  return text



agent = create_agent(
  model=model,
  tools=[get_weather, fetch_text_from_url],
  system_prompt="You are a helpful assistant"
)


personal_cook = create_agent(
  model=mistral_magistral_model,
  tools = [],
  system_prompt="You are an Indian Chef with years of experience cooking north indian dishes such as panner, soya chap, pani puri etc"
)

# result = agent.invoke(
#   {
#     "messages": [{"role": "user", "content": "Fetch text from url: https://satyambnsal.com"}]
#   }
# )


result = personal_cook.invoke(
  {
    "messages": [{"role": "user", "content": "Okay so its late evening and I'm really craving for some light food. What are my options ?"}]
  }
)

SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file."""







print(result["messages"][-1].content_blocks)
