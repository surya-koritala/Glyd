#!/usr/bin/env python3
"""tiny_check.py's streamed LlamaIndex check, with what went over the wire printed: the arguments LlamaIndex joined from the stream and sent back in the
assistant's tool call, and the raw stream of the forced call.

    python3 probe_llamaindex.py URL

As run in rest.sh it stopped on its own error before a request ("no running event loop": the async client is made outside the agent's loop), so it read
nothing; #1006 holds the next step.
"""
import asyncio
import json
import sys
from typing import Literal

import httpx
from llama_index.core import set_global_tokenizer
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel, Field

base = sys.argv[1].rstrip("/")
set_global_tokenizer(lambda text: text.split())
bodies, raw = [], []


async def take(request):
    if request.content:
        bodies.append(json.loads(request.content))


async def keep(response):
    if "text/event-stream" in response.headers.get("content-type", "") and len(raw) == 0:
        await response.aread()
        raw.append(response.text)


class Weather(BaseModel):
    city: Literal["Paris", "Rome"]
    days: int = Field(ge=1, le=9)


def get_weather(city: str, days: int) -> str:
    return "18 C"


tool = FunctionTool.from_defaults(fn=get_weather, name="get_weather", description="Get the weather", fn_schema=Weather)
client = httpx.AsyncClient(event_hooks={"request": [take], "response": [keep]}, timeout=300)
llm = OpenAILike(model="m", api_base=base + "/v1", api_key="none", is_chat_model=True, is_function_calling_model=True, temperature=1.0, max_tokens=1500, max_retries=0,
                 timeout=300, additional_kwargs={"seed": 17, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}, async_http_client=client)
agent = FunctionAgent(tools=[tool], llm=llm, initial_tool_choice="get_weather", streaming=True)
try:
    print("result:", asyncio.run(agent.run(user_msg="What is the weather in Paris?", max_iterations=4)))
except Exception as e:
    print("error:", type(e).__name__, e)
for b in bodies:
    for m in b.get("messages") or []:
        if m.get("tool_calls"):
            print("sent back:", json.dumps(m["tool_calls"]))
print("the forced call's stream:")
print("\n".join(l for l in (raw[0] if raw else "").splitlines() if l.startswith("data:"))[:4000])
