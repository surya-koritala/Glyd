#!/usr/bin/env python3
"""A gateway and two agent frameworks against `glyd serve` on a random model (`logitsmodel qwen35 DIR --servable`, as tiny_check.py): LiteLLM's proxy in front of Glyd, spoken to with the OpenAI SDK
(chat, streams, tools, a JSON schema, usage, embeddings), LangGraph (a graph with a tool and a checkpoint) and PydanticAI (typed output). The words are random characters, so what is checked is the shapes, the
counts and what a grammar holds, and that each error of the server's (a wrong key, a prompt too long, a full queue, a key past its rate) reaches the client's user in the server's words and with its status.
crewai_check.py and ai_sdk_check.mts are the same for CrewAI and the Vercel AI SDK, each in an environment of its own; scripts/ci_serve_frameworks.sh starts the servers and runs all three.

    python3 tests/clients/frameworks_check.py URL --key-file FILE --busy URL --embed URL --litellm PROGRAM

`--busy`: a server of `--users 1 --max-queued-requests 1 --key-policy "$(python3 tests/clients/frameworks_check.py --policy)"`. `--embed`: one of an embedding model. `--litellm`: the `litellm` program of
an environment that has `litellm[proxy]`.

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import importlib.metadata
import json
import operator
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Annotated, Literal, TypedDict

import httpx
import openai

from held import CITIES, LIMITED, LONG, NOTHINK, QUEUE_FULL, RATE_LIMIT, SEED, TOKENS, TOO_LONG, WRONG_KEY, Busy, check, done, failures, policy, refused, spend

ASK = [{"role": "user", "content": "What is the weather in Paris?"}]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "enum": list(CITIES)}, "days": {"type": "integer", "enum": [1, 2, 3]}}, "required": ["city", "days"], "additionalProperties": False}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": SCHEMA}}
FORCED = {"type": "function", "function": {"name": "get_weather"}}


def held_to_schema(d):
    assert set(d) == {"city", "days"} and d["city"] in CITIES and d["days"] in (1, 2, 3), d


class Proxy:
    """LiteLLM's proxy on a free port of this computer, its settings in a folder of its own. It sends nothing out: no telemetry, and its table of models' prices is the one it comes with."""

    def __init__(self, program, a, key):
        self.dir = tempfile.TemporaryDirectory()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        model = lambda name, base, key: {"model_name": name, "litellm_params": {"model": "openai/glyd", "api_base": base + "/v1", "api_key": key}}
        config = {
            "model_list": [model("glyd", a.base, key), model("wrong-key", a.base, "wrong"), model("busy", a.busy, "none"), model("limited", a.busy, LIMITED), model("embed", a.embed, "none")],
            # (one server behind each name: no other to go to, and an error is told at once)
            "router_settings": {"num_retries": 0, "disable_cooldowns": True},
        }
        path = os.path.join(self.dir.name, "config.yaml")
        with open(path, "w") as f:
            json.dump(config, f)  # (JSON is YAML)
        self.log = open(os.path.join(self.dir.name, "log"), "w+")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "LITELLM_", "DATABASE_"))}
        # (the proxy's own key, which it does not start without: a client gives this one, and the proxy gives the server's)
        self.key = "sk-" + secrets.token_hex(24)
        env.update(LITELLM_TELEMETRY="False", LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_MASTER_KEY=self.key, HOME=self.dir.name)
        self.process = subprocess.Popen([program, "--config", path, "--host", "127.0.0.1", "--port", str(port), "--telemetry", "False"], stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=self.dir.name,
                                        start_new_session=True)
        for _ in range(240):
            if self.process.poll() is not None:
                break
            try:
                if httpx.get(self.base + "/health/liveliness", timeout=5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        said = self.said()
        self.close()
        raise RuntimeError("LiteLLM's proxy did not start:\n" + said)

    def said(self):
        self.log.flush()
        with open(self.log.name) as f:
            return f.read()[-4000:]

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.log.close()
        self.dir.cleanup()


def litellm_checks(a, key):
    proxy = Proxy(a.litellm, a, key)
    try:
        c = openai.OpenAI(base_url=proxy.base + "/v1", api_key=proxy.key, max_retries=0, timeout=300)
        direct = openai.OpenAI(base_url=a.base + "/v1", api_key=key, max_retries=0, timeout=300)
        # (greedy: the same request writes the same reply, through the proxy and without it)
        same = {"messages": ASK, "max_tokens": 24, "temperature": 0, "extra_body": NOTHINK}

        @check
        def litellm_chat_and_usage():
            r, d = c.chat.completions.create(model="glyd", **same), direct.chat.completions.create(model="glyd", **same)
            assert (r.choices[0].message.content or "") == (d.choices[0].message.content or "") and r.choices[0].finish_reason == d.choices[0].finish_reason, (r, d)
            u, v = r.usage, d.usage
            assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (v.prompt_tokens, v.completion_tokens, v.total_tokens) and u.completion_tokens > 0, (u, v)

        @check
        def litellm_stream_and_usage():
            text = lambda chunks: "".join(x.choices[0].delta.content or "" for x in chunks if x.choices)
            go = lambda client: list(client.chat.completions.create(model="glyd", stream=True, stream_options={"include_usage": True}, **same))
            r, d = go(c), go(direct)
            assert text(r) == text(d), (text(r), text(d))
            ends = [x.choices[0].finish_reason for x in r if x.choices and x.choices[0].finish_reason]
            assert len(ends) == 1 and ends[0] in ("stop", "length"), ends
            assert r[-1].usage.completion_tokens == d[-1].usage.completion_tokens and r[-1].usage.prompt_tokens == d[-1].usage.prompt_tokens, (r[-1], d[-1])

        @check
        def litellm_forced_tool_calls():
            forced = {"model": "glyd", "messages": ASK, "tools": [TOOL], "tool_choice": FORCED, "max_tokens": TOKENS, "temperature": 1.0, "seed": SEED, "extra_body": NOTHINK}
            r = c.chat.completions.create(**forced)
            call = r.choices[0].message.tool_calls[0]
            assert call.function.name == "get_weather" and call.id and r.choices[0].finish_reason in ("tool_calls", "stop"), r
            held_to_schema(json.loads(call.function.arguments))
            name, args, ident = None, "", None
            for x in c.chat.completions.create(stream=True, **forced):
                for t in (x.choices[0].delta.tool_calls or []) if x.choices else []:
                    name, ident = name or t.function.name, ident or t.id
                    args += t.function.arguments or ""
            assert name == "get_weather" and ident, (name, ident)
            held_to_schema(json.loads(args))
            # (and the result sent back through the proxy)
            back = ASK + [r.choices[0].message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": call.id, "content": "18 C"}]
            assert c.chat.completions.create(model="glyd", messages=back, tools=[TOOL], max_tokens=8, extra_body=NOTHINK).usage.prompt_tokens > r.usage.prompt_tokens

        @check
        def litellm_json_schema():
            r = c.chat.completions.create(model="glyd", messages=ASK, max_tokens=TOKENS, temperature=1.0, extra_body=NOTHINK,
                                          response_format={"type": "json_schema", "json_schema": {"name": "w", "schema": SCHEMA, "strict": True}})
            held_to_schema(json.loads(r.choices[0].message.content))

        @check
        def litellm_embeddings():
            texts = ["a cat", "a dog and a cat"]
            r = c.embeddings.create(model="embed", input=texts, encoding_format="float")
            d = openai.OpenAI(base_url=a.embed + "/v1", api_key="none").embeddings.create(model="embed", input=texts, encoding_format="float")
            assert len(r.data) == 2 and r.usage.prompt_tokens == d.usage.prompt_tokens > 0, (r.usage, d.usage)
            for x, y in zip(r.data, d.data):
                assert x.index == y.index and len(x.embedding) == len(y.embedding) and all(abs(p - q) < 1e-5 for p, q in zip(x.embedding, y.embedding))

        @check
        def litellm_errors():
            say = lambda name, content="Hi", **k: c.chat.completions.create(model=name, messages=[{"role": "user", "content": content}], max_tokens=8, **k)
            assert isinstance(refused(lambda: say("wrong-key"), WRONG_KEY), openai.AuthenticationError)
            assert isinstance(refused(lambda: say("glyd", LONG), TOO_LONG), openai.BadRequestError)
            assert isinstance(refused(lambda: list(say("glyd", LONG, stream=True)), TOO_LONG), openai.BadRequestError)
            with Busy(a.busy):
                refused(lambda: say("busy"), QUEUE_FULL)
            spend(a.busy)
            assert isinstance(refused(lambda: say("limited"), RATE_LIMIT), openai.RateLimitError)

        if failures:
            print("== the proxy's log\n" + proxy.said())
    finally:
        proxy.close()


def langgraph_checks(a, key):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode

    def llm(base=a.base, key=key, **k):
        return ChatOpenAI(base_url=base + "/v1", api_key=key, model="glyd", max_retries=0, extra_body=NOTHINK, stream_usage=True, **k)

    calls = []

    @tool
    def get_weather(city: Literal["Paris", "Rome", "Oslo"], days: Literal[1, 2, 3]) -> str:
        """Get the weather"""
        calls.append({"city": city, "days": days})
        return "18 C"

    class State(TypedDict):
        messages: Annotated[list, add_messages]
        turns: Annotated[int, operator.add]

    def graph(**compiled):
        first = llm(max_tokens=TOKENS, temperature=1.0, seed=SEED).bind_tools([get_weather], tool_choice="get_weather")
        after = llm(max_tokens=12, temperature=0)

        # (a turn's first reply is a forced call; the reply that has the tool's result is whatever the weights write)
        def agent(state):
            model = after if isinstance(state["messages"][-1], ToolMessage) else first
            return {"messages": [model.invoke(state["messages"])], "turns": 1}

        g = StateGraph(State)
        g.add_node("agent", agent)
        g.add_node("tools", ToolNode([get_weather]))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls and s["turns"] % 2 else END, ["tools", END])
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=InMemorySaver(), **compiled)

    ask = lambda text: {"messages": [HumanMessage(text)]}
    on = lambda name: {"configurable": {"thread_id": name}}

    @check
    def langgraph_a_tool_and_a_thread_that_goes_on():
        g = graph()
        out = g.invoke(ask("What is the weather in Paris?"), on("one"))["messages"]
        assert [type(m) for m in out] == [HumanMessage, AIMessage, ToolMessage, AIMessage], out
        held_to_schema(out[1].tool_calls[0]["args"])
        assert out[2].content == "18 C" and calls[-1] == out[1].tool_calls[0]["args"] and out[3].usage_metadata["output_tokens"] > 0, out
        # (the thread's second turn has the first in its prompt; another thread does not)
        again = g.invoke(ask("And tomorrow?"), on("one"))["messages"]
        other = g.invoke(ask("And tomorrow?"), on("two"))["messages"]
        assert len(again) == 8 and len(other) == 4 and [m.id for m in again[:4]] == [m.id for m in out], (again, other)
        assert again[5].usage_metadata["input_tokens"] > other[1].usage_metadata["input_tokens"], (again[5], other[1])

    @check
    def langgraph_stopped_before_the_tool_and_resumed():
        g, before = graph(interrupt_before=["tools"]), len(calls)
        g.invoke(ask("What is the weather in Rome?"), on("one"))
        assert g.get_state(on("one")).next == ("tools",) and len(calls) == before
        out = g.invoke(None, on("one"))["messages"]
        assert len(calls) == before + 1 and [type(m) for m in out] == [HumanMessage, AIMessage, ToolMessage, AIMessage], out

    @check
    def langgraph_streams_the_replies_tokens():
        parts = [(m, meta) for m, meta in graph().stream(ask("What is the weather in Oslo?"), on("one"), stream_mode="messages")]
        pieces = [t for m, _ in parts for t in getattr(m, "tool_call_chunks", [])]
        held_to_schema(json.loads("".join(t["args"] or "" for t in pieces)))
        assert len(pieces) > 1 and any(isinstance(m, ToolMessage) for m, _ in parts), parts

    @check
    def langgraph_errors():
        def one(model, text="Hi"):
            g = StateGraph(State)
            g.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
            g.add_edge(START, "agent")
            return g.compile().invoke(ask(text))

        refused(lambda: one(llm(key="wrong", max_tokens=8)), WRONG_KEY)
        refused(lambda: one(llm(max_tokens=8), LONG), TOO_LONG)
        with Busy(a.busy):
            refused(lambda: one(llm(a.busy, "none", max_tokens=8)), QUEUE_FULL)
        spend(a.busy)
        refused(lambda: one(llm(a.busy, LIMITED, max_tokens=8)), RATE_LIMIT)


def pydantic_ai_checks(a, key):
    from pydantic import BaseModel
    from pydantic_ai import Agent, NativeOutput, ToolOutput
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    class Weather(BaseModel):
        city: Literal["Paris", "Rome", "Oslo"]
        days: Literal[1, 2, 3]

    def model(base=a.base, key=key):
        return OpenAIChatModel("glyd", provider=OpenAIProvider(openai_client=openai.AsyncOpenAI(base_url=base + "/v1", api_key=key, max_retries=0, timeout=300)))

    settings = {"max_tokens": TOKENS, "temperature": 1.0, "seed": SEED, "extra_body": NOTHINK}

    # (no retries: the first reply is of the type, or the run raises)
    @check
    def pydantic_ai_typed_output_through_a_tool():
        r = Agent(model(), output_type=ToolOutput(Weather), retries=0, model_settings=settings).run_sync("What is the weather in Paris?")
        assert isinstance(r.output, Weather) and r.usage.input_tokens > 0 and r.usage.output_tokens > 0, r

    @check
    def pydantic_ai_typed_output_through_a_json_schema():
        r = Agent(model(), output_type=NativeOutput(Weather), retries=0, model_settings=settings).run_sync("What is the weather in Paris?")
        assert isinstance(r.output, Weather), r

    @check
    def pydantic_ai_typed_output_streamed():
        import asyncio

        async def run():
            async with Agent(model(), output_type=ToolOutput(Weather), retries=0, model_settings=settings).run_stream("What is the weather in Paris?") as r:
                return await r.get_output(), r.usage

        out, usage = asyncio.run(run())
        assert isinstance(out, Weather) and usage.output_tokens > 0, (out, usage)

    @check
    def pydantic_ai_errors():
        say = lambda m, text="Hi": Agent(m, retries=0, model_settings={"max_tokens": 8}).run_sync(text)
        refused(lambda: say(model(key="wrong")), WRONG_KEY)
        refused(lambda: say(model(), LONG), TOO_LONG)
        with Busy(a.busy):
            refused(lambda: say(model(a.busy, "none")), QUEUE_FULL)
        spend(a.busy)
        refused(lambda: say(model(a.busy, LIMITED)), RATE_LIMIT)


def main():
    if sys.argv[1:] == ["--policy"]:
        print(policy())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--key-file", required=True, help="the server's key")
    ap.add_argument("--busy", required=True, help="a server of one user and one place in its queue")
    ap.add_argument("--embed", required=True, help="a server of an embedding model")
    ap.add_argument("--litellm", required=True, help="the litellm program")
    ap.add_argument("--only", action="append", default=[], choices=["litellm", "langgraph", "pydantic_ai"])
    a = ap.parse_args()
    a.base, a.busy, a.embed = a.base.rstrip("/"), a.busy.rstrip("/"), a.embed.rstrip("/")
    with open(a.key_file) as f:
        key = f.read().strip()
    print(", ".join(f"{p} {importlib.metadata.version(p)}" for p in ("langgraph", "langchain-openai", "pydantic-ai-slim", "openai")))
    print(subprocess.run([os.path.join(os.path.dirname(a.litellm), "python"), "-c", "import importlib.metadata as m; print('litellm', m.version('litellm'))"], capture_output=True, text=True).stdout.strip())
    for name, run in (("litellm", litellm_checks), ("langgraph", langgraph_checks), ("pydantic_ai", pydantic_ai_checks)):
        if not a.only or name in a.only:
            run(a, key)
    done()


main()
