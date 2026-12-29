#!/usr/bin/env python3
"""The clients against `glyd serve` on a random model (`glyd-engine logitsmodel qwen35 DIR --servable`: Qwen3.8's layout, a character-level tokenizer, Qwen3.8's chat template). Its words are random characters, so
what is checked is what a client can rely on whatever the weights write: the shape of every reply and stream, the counts, the usage, and what a grammar holds: a JSON schema's document and a forced tool call's arguments
are valid (checked against the schema, its required keys too), through the OpenAI SDK (chat, Responses), the Anthropic SDK, the `ollama` library, LangChain's three chat models, and two agent frameworks: the OpenAI Agents SDK
(on chat completions and on Responses) and LlamaIndex's FunctionAgent (a forced call, its result, and the model's reply).
A gateway and more frameworks, each in an environment of its own where it needs one: frameworks_check.py (LiteLLM's proxy, LangGraph, PydanticAI), crewai_check.py and ai_sdk_check.mts, run by scripts/ci_serve_frameworks.sh.

    pip install openai anthropic ollama requests jsonschema langchain-openai langchain-anthropic langchain-ollama openai-agents llama-index-llms-openai-like
    python3 tests/clients/tiny_check.py http://127.0.0.1:8238 [--seed N] [--only NAME] [--key-file FILE] [--cluster]

`--cluster`: the server is a machine of a cluster (`glyd cluster`, its key in `api-key`), which holds no reply to a form yet: each check of a schema or of a forced call is that it is refused in words.

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import json
import os
import sys
import time
import traceback

import anthropic
import httpx
import jsonschema
import ollama
import openai
import requests
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
# (the values are bounded: a model that writes random characters ends a free string once in a long while, and a reply that is cut at its length is not a document)
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"enum": ["Paris", "Rome", "Oslo"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 9},
        "sunny": {"type": "boolean"},
        "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2},
    },
    "required": ["city", "days", "sunny", "tags"],
    "additionalProperties": False,
}
TOOL_SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}, "days": {"type": "integer", "minimum": 1, "maximum": 9}}, "required": ["city", "days"]}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": TOOL_SCHEMA}}
OTHER = {"type": "function", "function": {"name": "get_time", "description": "Get the time", "parameters": {"type": "object", "properties": {"zone": {"enum": ["UTC", "CET"]}}, "required": ["zone"]}}}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
# (every forced call is sampled with one seed, so the same request writes the same call; `--seed N` picks another. Every call carries the tool's required keys whatever the
# seed, as the grammar holds them.
# A call's token budget is far past what a call takes, as a call is as long as the weights make it: 1,200 forced calls at random seeds took 14 to 349 tokens, and a budget of 300 once
# ended one as `length`, half-written. The prompt of a tool's request is some 1,400 tokens of this model's characters, and the context is 4,096.)
SEED = 17
CALL_TOKENS = 1500
only = []
cluster = []
failures = []


def check(fn):
    if only and not any(o in fn.__name__ for o in only):
        return fn
    try:
        fn()
        print(f"PASS {fn.__name__}")
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()
    return fn


def held(fn):
    """`check` of what a grammar holds: on a cluster, that it is refused, naming the reason."""
    if not cluster:
        return check(fn)

    def refused():
        try:
            fn()
        except Exception as e:
            if "is not supported by a cluster yet" in str(e):
                return
            raise
        raise AssertionError("answered")

    refused.__name__ = fn.__name__ + "_or_refused"
    return check(refused)


def valid(doc, schema=SCHEMA):
    jsonschema.validate(doc, schema)


def valid_call(args, schema):
    """A forced call's arguments are valid against the tool's schema, its `required` keys there: a call of `{}` to a tool that requires keys is not."""
    for k in schema.get("required", []):
        assert k in args, f"the required key {k!r} is not in the call's arguments {args}"
    jsonschema.validate(args, schema)


def bare(schema):
    """A schema without what a framework adds to the one it derives from a function or a model: titles and descriptions, and `additionalProperties: false` (LlamaIndex puts it on every tool). A call
    that is of the tool's parameters alone is valid with and without it, so what is left is what the values may be."""
    if isinstance(schema, list):
        return [bare(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: ({n: bare(v) for n, v in x.items()} if k == "properties" else bare(x)) for k, x in schema.items() if k not in ("title", "description", "additionalProperties")}


class Wire:
    """The requests a client sent, read off its HTTP client (an httpx event hook), so that the tool a check holds a call to is the tool that went over the wire: a framework that derives its tool's schema
    from a function or a model can make it looser than the one the check validates against, and then random weights write calls that fail the check, which is no fault of the server's."""

    def __init__(self):
        self.bodies = []

    def _take(self, request):
        if request.content:
            self.bodies.append(json.loads(request.content))

    async def _take_async(self, request):
        self._take(request)

    def sync_client(self):
        return httpx.Client(event_hooks={"request": [self._take]}, timeout=300)

    def async_client(self):
        return httpx.AsyncClient(event_hooks={"request": [self._take_async]}, timeout=300)

    def parameters(self, name):
        """The parameters every request sent for the tool `name` (a chat tool's `function.parameters`, a Responses tool's `parameters`)."""
        out = []
        for body in self.bodies:
            for t in body.get("tools") or []:
                f = t.get("function", t)
                if f.get("name") == name:
                    out.append(f["parameters"])
        return out

    def held_to(self, name, schema):
        sent = self.parameters(name)
        assert sent, f"{name} was never sent: {self.bodies}"
        for p in sent:
            assert bare(p) == bare(schema), f"{name} went over the wire as {p}, not as the schema the call is checked against: {schema}"

    def round_trips(self):
        """(name, arguments, output) of each call whose result the last request carried back: a chat assistant message's `tool_calls` with the `tool` message of the same id, a Responses `function_call` item with
        its `function_call_output`. What the framework sent is the record: the call as the server wrote it, and the result as the framework's tool made it."""
        calls, outputs = {}, {}
        for body in self.bodies:
            for m in body.get("messages") or []:
                for t in m.get("tool_calls") or []:
                    calls[t["id"]] = (t["function"]["name"], t["function"]["arguments"])
                if m.get("role") == "tool":
                    outputs[m["tool_call_id"]] = m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"])
            for i in body["input"] if isinstance(body.get("input"), list) else []:
                if i.get("type") == "function_call":
                    calls[i["call_id"]] = (i["name"], i["arguments"])
                if i.get("type") == "function_call_output":
                    outputs[i["call_id"]] = i["output"]
        return [(*calls[k], outputs[k]) for k in outputs if k in calls]


def main():
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--seed", type=int, default=SEED, help="the seed of every forced call")
    ap.add_argument("--only", action="append", default=[], help="run only the checks whose name holds this (again for more)")
    ap.add_argument("--key-file", help="the server's key")
    ap.add_argument("--cluster", action="store_true", help="the server is a machine of a cluster")
    a = ap.parse_args()
    SEED = a.seed
    key = "none"
    if a.key_file:
        with open(a.key_file) as f:
            key = f.read().strip()
    bearer = {"Authorization": f"Bearer {key}"}
    if a.cluster:
        cluster.append(True)
    only.extend(a.only)
    base = a.base.rstrip("/")
    c = OpenAI(base_url=base + "/v1", api_key=key, max_retries=0, timeout=300)
    model = c.models.list().data[0].id
    ask = [{"role": "user", "content": "What is the weather in Paris?"}]

    # ---- OpenAI: chat ----
    @check
    def openai_models_and_chat():
        assert c.models.retrieve(model).id == model
        r = c.chat.completions.create(model=model, messages=ask, max_tokens=24, extra_body=NOTHINK)
        assert r.object == "chat.completion" and r.choices[0].message.role == "assistant" and r.choices[0].finish_reason in ("stop", "length")
        assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens and 0 < r.usage.completion_tokens <= 24

    @check
    def openai_stream_and_usage():
        chunks = list(c.chat.completions.create(model=model, messages=ask, max_tokens=24, stream=True, stream_options={"include_usage": True}, extra_body=NOTHINK))
        assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens > 0
        assert chunks[0].choices[0].delta.role == "assistant"
        ends = [x.choices[0].finish_reason for x in chunks if x.choices and x.choices[0].finish_reason]
        assert ends, chunks
        # (random weights may end the reply at once with the end token: then there is no text, and the reply says it stopped. They may also write
        # only markup the reader holds back (an opened tool call or thinking tag: main's GPU job had 24 such tokens and no text, twice), and then
        # the reply was cut at the length having used all of it)
        text = "".join(x.choices[0].delta.content or "" for x in chunks if x.choices)
        assert text or ends[-1] == "stop" or chunks[-1].usage.completion_tokens == 24, (ends, chunks[-1].usage)

    @check
    def openai_thinking_is_reasoning():
        # (the template opens the thinking: what a random model writes is its reasoning, and none of it is the answer)
        r = c.chat.completions.create(model=model, messages=ask, max_tokens=24)
        m = r.model_dump()["choices"][0]["message"]
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        # (what it writes first is reasoning, and none of it is the answer: with no reasoning there is no answer either. Random weights can close the thinking (or end)
        # at once, or write only tokens that are no text (spaces trimmed, special tokens): main's GPU job had 24 of those, and nothing in either field.
        # Most of the model's 4,096 ids are no character of its tokenizer's 105, so the thinking can also close after tokens of no text and the answer after it
        # have some (run 48192994794: 15 thinking tokens, no reasoning, the answer 'W'): the answer is then no longer than the tokens after the thinking, a
        # character a token, which the usage's reasoning_tokens (the closing mark counted) leaves)
        def after_thinking(text, u):
            rt = u.completion_tokens_details.reasoning_tokens if u and u.completion_tokens_details else None
            return rt is not None and len(text.strip()) <= u.completion_tokens - rt
        assert reasoning or not (m.get("content") or "").strip() or r.usage.completion_tokens <= 2 or after_thinking(m.get("content") or "", r.usage), r.model_dump()
        assert r.choices[0].finish_reason in ("stop", "length"), r.model_dump()
        chunks = list(c.chat.completions.create(model=model, messages=ask, max_tokens=24, stream=True, stream_options={"include_usage": True}))
        streamed = "".join((x.choices[0].delta.model_dump().get("reasoning_content") or x.choices[0].delta.model_dump().get("reasoning") or "") for x in chunks if x.choices)
        answer = "".join((x.choices[0].delta.content or "") for x in chunks if x.choices)
        assert streamed or not answer.strip() or (chunks[-1].usage and chunks[-1].usage.completion_tokens <= 2) or len([x for x in chunks if x.choices]) <= 3 \
            or after_thinking(answer, chunks[-1].usage), chunks

    @check
    def openai_several_choices_and_a_seed():
        r = c.chat.completions.create(model=model, messages=ask, max_tokens=12, n=2, temperature=1.0, extra_body=NOTHINK)
        assert [x.index for x in r.choices] == [0, 1]
        q = lambda: c.chat.completions.create(model=model, messages=ask, max_tokens=12, temperature=1.0, seed=5, extra_body=NOTHINK).choices[0].message.content
        assert q() == q()

    # ---- OpenAI: what a grammar holds ----
    @held
    def openai_json_schema_is_valid():
        for stream in (False, True):
            r = c.chat.completions.create(model=model, messages=ask, max_tokens=200, temperature=1.0, extra_body=NOTHINK, stream=stream,
                                          response_format={"type": "json_schema", "json_schema": {"name": "w", "schema": SCHEMA, "strict": True}})
            text = "".join(x.choices[0].delta.content or "" for x in r if x.choices) if stream else r.choices[0].message.content
            valid(json.loads(text))

    @held
    def openai_json_object_is_json():
        r = c.chat.completions.create(model=model, messages=ask, max_tokens=200, temperature=1.0, extra_body=NOTHINK, response_format={"type": "json_object"})
        # (free strings are as long as the weights make them: a document is whole where the reply ended, else it was cut at its length)
        if r.choices[0].finish_reason == "stop":
            assert isinstance(json.loads(r.choices[0].message.content), dict)
        else:
            assert r.choices[0].finish_reason == "length" and r.choices[0].message.content.lstrip().startswith("{")

    @held
    def openai_forced_tool_calls_are_valid():
        for choice, names in (({"type": "function", "function": {"name": "get_weather"}}, ["get_weather"]), ("required", ["get_weather", "get_time"])):
            r = c.chat.completions.create(model=model, messages=ask, tools=[TOOL, OTHER], tool_choice=choice, max_tokens=CALL_TOKENS, temperature=1.0, seed=SEED, extra_body=NOTHINK)
            call = r.choices[0].message.tool_calls[0]
            assert r.choices[0].finish_reason in ("tool_calls", "stop") and call.function.name in names, r  # (not "length": the call was written whole)
            args = json.loads(call.function.arguments)
            valid_call(args, TOOL_SCHEMA if call.function.name == "get_weather" else OTHER["function"]["parameters"])
        s = c.chat.completions.create(model=model, messages=ask, tools=[TOOL], tool_choice={"type": "function", "function": {"name": "get_weather"}}, max_tokens=CALL_TOKENS, temperature=1.0, seed=SEED, stream=True, extra_body=NOTHINK)
        name, args = None, ""
        for x in s:
            for t in (x.choices[0].delta.tool_calls or []) if x.choices else []:
                name = name or t.function.name
                args += t.function.arguments or ""
        assert name == "get_weather"
        valid_call(json.loads(args), TOOL_SCHEMA)

    @held
    def openai_streamed_call_is_one_entry_a_chunk():
        # (#1006: a chunk's `tool_calls` has one entry for each call, as OpenAI and vLLM stream it: a call's start and the arguments the same chunk carries are one entry,
        # since LlamaIndex reads a chunk's first entry alone. `stream_interval` 64 makes each chunk carry the tokens of many steps, the start among them: the call is
        # required, so the model writes its name, which the grammar holds)
        body = {"model": model, "messages": ask, "tools": [TOOL], "tool_choice": "required", "max_tokens": CALL_TOKENS, "temperature": 1.0, "seed": SEED, "stream": True,
                "stream_interval": 64, **NOTHINK}
        entries, args = [], ""
        with httpx.stream("POST", base + "/v1/chat/completions", json=body, headers=bearer, timeout=300) as r:
            if r.status_code != 200:
                raise AssertionError(r.read().decode())
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for ch in json.loads(line[6:]).get("choices") or []:
                    calls = (ch.get("delta") or {}).get("tool_calls") or []
                    indexes = [t["index"] for t in calls]
                    assert len(indexes) == len(set(indexes)), f"two entries of one call in a chunk: {calls}"
                    entries += calls
        assert entries and entries[0].get("id") and entries[0]["function"].get("name") == "get_weather", entries
        args = "".join(t["function"].get("arguments") or "" for t in entries if t["index"] == 0)
        valid_call(json.loads(args), TOOL_SCHEMA)

    @check
    def openai_tool_result_is_read():
        call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 1})}}
        r = c.chat.completions.create(model=model, tools=[TOOL], max_tokens=16, extra_body=NOTHINK,
                                      messages=ask + [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "call_1", "content": "18 C"}])
        assert r.usage.prompt_tokens > 20

    # ---- OpenAI: Responses ----
    @held
    def responses_shapes_and_forced_call():
        r = c.responses.create(model=model, input="Hi", max_output_tokens=16, reasoning={"effort": "none"})
        assert r.object == "response" and r.status in ("completed", "incomplete") and r.output and r.usage.total_tokens == r.usage.input_tokens + r.usage.output_tokens
        r = c.responses.create(model=model, input="Weather?", max_output_tokens=CALL_TOKENS, temperature=1.0, extra_body={"seed": SEED}, reasoning={"effort": "none"}, tool_choice={"type": "function", "name": "get_weather"},
                               tools=[{"type": "function", "name": "get_weather", "description": "w", "parameters": TOOL_SCHEMA}])
        call = next(i for i in r.output if i.type == "function_call")
        assert call.name == "get_weather"
        valid_call(json.loads(call.arguments), TOOL_SCHEMA)
        r = c.responses.create(model=model, input="Weather?", max_output_tokens=200, reasoning={"effort": "none"},
                               text={"format": {"type": "json_schema", "name": "w", "schema": SCHEMA, "strict": True}})
        valid(json.loads(r.output_text))
        with c.responses.stream(model=model, input="Hi", max_output_tokens=16, reasoning={"effort": "none"}) as s:
            kinds = [e.type for e in s]
        assert kinds[0] == "response.created" and kinds[-1] in ("response.completed", "response.incomplete"), kinds

    @check
    def responses_stored_continued_background_and_cancelled():
        # the store through the SDK: retrieve, go on from, run in the background and read until it ends, cancel one that runs; another key finds none
        r = c.responses.create(model=model, input="Hi", max_output_tokens=16, reasoning={"effort": "none"})
        assert c.responses.retrieve(r.id).id == r.id and r.store is True
        r2 = c.responses.create(model=model, input="Again", previous_response_id=r.id, max_output_tokens=16, reasoning={"effort": "none"})
        assert r2.previous_response_id == r.id and r2.usage.input_tokens > r.usage.input_tokens, (r.usage, r2.usage)
        b = c.responses.create(model=model, input="Hi", max_output_tokens=16, background=True, reasoning={"effort": "none"})
        assert b.status == "queued" and b.background is True, b
        for _ in range(600):
            b = c.responses.retrieve(b.id)
            if b.status not in ("queued", "in_progress"):
                break
            time.sleep(0.1)
        assert b.status in ("completed", "incomplete") and b.output, b.status
        long = c.responses.create(model=model, input="Count", max_output_tokens=3000, background=True, reasoning={"effort": "none"})
        assert c.responses.cancel(long.id).status == "cancelled" and c.responses.retrieve(long.id).status == "cancelled"
        other = OpenAI(base_url=base + "/v1", api_key="another-key", max_retries=0, timeout=60)
        for f in (lambda: other.responses.retrieve(r.id), lambda: other.responses.cancel(long.id), lambda: other.responses.delete(r.id)):
            try:
                f()
                raise AssertionError("another key found a response")
            except openai.AuthenticationError if cluster else openai.NotFoundError:
                pass
        assert c.responses.retrieve(r.id).id == r.id

    @check
    def openai_errors():
        for kwargs in ({"n": 0}, {"temperature": "hot"}):
            try:
                c.chat.completions.create(model=model, messages=ask, **kwargs)
                raise AssertionError(f"{kwargs} answered")
            except openai.BadRequestError as e:
                assert e.body["type"] == "invalid_request_error", e.body

    # ---- Anthropic ----
    ac = anthropic.Anthropic(base_url=base, api_key=key, max_retries=0, timeout=300)
    ATOOL = {"name": "get_weather", "description": "Get the weather", "input_schema": TOOL_SCHEMA}

    @check
    def anthropic_messages_stream_and_counts():
        r = ac.messages.create(model="claude-sonnet-5-5", max_tokens=16, messages=ask)
        assert r.type == "message" and r.stop_reason in ("end_turn", "max_tokens", "stop_sequence") and r.usage.input_tokens > 0 and r.usage.output_tokens > 0
        with ac.messages.stream(model="claude-sonnet-5-5", max_tokens=16, messages=ask) as s:
            kinds = [e.type for e in s]
            final = s.get_final_message()
        assert kinds[0] == "message_start" and kinds[-1] == "message_stop" and "message_delta" in kinds, kinds
        assert final.usage.output_tokens > 0
        assert ac.messages.count_tokens(model="claude-sonnet-5-5", messages=ask, tools=[ATOOL]).input_tokens > 10

    @held
    def anthropic_forced_tool_use_is_valid():
        # (the Messages API has no seed: greedy decoding writes the same call every time)
        r = ac.messages.create(model="claude-sonnet-5-5", max_tokens=CALL_TOKENS, messages=ask, tools=[ATOOL], tool_choice={"type": "tool", "name": "get_weather"}, extra_body={"temperature": 0})
        tu = next(b for b in r.content if b.type == "tool_use")
        assert tu.name == "get_weather" and tu.id.startswith("toolu_") and r.stop_reason == "tool_use", r
        valid_call(tu.input, TOOL_SCHEMA)
        with ac.messages.stream(model="claude-sonnet-5-5", max_tokens=CALL_TOKENS, messages=ask, tools=[ATOOL], tool_choice={"type": "any"}, extra_body={"temperature": 0}) as s:
            kinds = [getattr(getattr(e, "delta", None), "type", e.type) for e in s]
            final = s.get_final_message()
        assert "input_json_delta" in kinds, kinds
        valid_call(next(b for b in final.content if b.type == "tool_use").input, TOOL_SCHEMA)

    @check
    def anthropic_thinking_block():
        r = ac.messages.create(model="claude-sonnet-5-5", max_tokens=1500, messages=ask, thinking={"type": "enabled", "budget_tokens": 1024})
        # (a thinking block comes first; random weights may close it at once, and then it is empty; with nothing in it, nothing of the thinking is an answer either)
        assert r.content and r.content[0].type == "thinking", r.content
        answer = "".join(b.text for b in r.content if b.type == "text")
        assert r.content[0].thinking.strip() or r.usage.output_tokens <= 2 or len(r.content) > 1 or not answer.strip(), r.content

    @check
    def anthropic_errors():
        try:
            ac.messages.create(model="m", max_tokens=8, messages=[{"role": "user", "content": "word " * 5000}])
            raise AssertionError("a prompt past the context answered")
        except anthropic.BadRequestError as e:
            assert e.body["error"]["type"] == "invalid_request_error", e.body

    # ---- Ollama ----
    oc = ollama.Client(host=base, headers=bearer)

    @check
    def ollama_chat_generate_and_names():
        r = oc.chat(model="m", messages=ask, options={"num_predict": 16}, think=False)
        assert r.done and r.message.role == "assistant" and r.eval_count > 0 and r.prompt_eval_count > 0 and r.done_reason in ("stop", "length")
        parts = list(oc.chat(model="m", messages=ask, options={"num_predict": 16}, think=False, stream=True))
        assert parts[-1].done and not any(p.done for p in parts[:-1])
        r = oc.generate(model="m", prompt="Hi", options={"num_predict": 16}, think=False)
        assert r.done and r.eval_count > 0
        m = oc.list().models[0]
        assert oc.show(m.model).details is not None and oc.ps().models[0].model == m.model
        r = requests.post(base + "/api/embed", json={"model": "m", "input": "x"}, headers=bearer)
        assert r.status_code == 400 and "not an embedding model" in r.json()["error"], r.text

    @held
    def ollama_format_schema_is_valid():
        r = oc.chat(model="m", messages=ask, format=SCHEMA, options={"num_predict": 200, "temperature": 1.0}, think=False)
        valid(json.loads(r.message.content))

    # ---- LangChain ----
    from langchain_anthropic import ChatAnthropic
    from langchain_ollama import ChatOllama
    from langchain_openai import ChatOpenAI

    @held
    def langchain_chat_models_and_forced_tools():
        models = [
            ChatOpenAI(base_url=base + "/v1", api_key=key, model="m", max_tokens=300, max_retries=0, extra_body=NOTHINK),
            ChatAnthropic(base_url=base, api_key=key, model="claude-sonnet-5-5", max_tokens=300, max_retries=0),
            ChatOllama(base_url=base, model="m", num_predict=300, reasoning=False, client_kwargs={"headers": bearer}),
        ]
        # (each chat model gets a reply; random weights may write only markup the reader holds back, so its text can be empty)
        for m in models:
            r = m.invoke("Hi")
            assert isinstance(r.content, (str, list)), (m, r)
        # (the tool the call is held to is the one bound: TOOL, whose schema the check reads. A tool made of a Python function is `city: str,
        # days: int`, which any string and any whole number satisfy, so random weights that write a city fail a check against TOOL_SCHEMA.
        # The budget and the seed are a forced call's, as above)
        forced = [
            ChatOpenAI(base_url=base + "/v1", api_key=key, model="m", max_tokens=CALL_TOKENS, temperature=1.0, seed=SEED, max_retries=0, extra_body=NOTHINK).bind_tools([TOOL], tool_choice="get_weather"),
            # (ChatAnthropic refuses a `temperature` for a model name like this one, so it goes in the request's own body)
            ChatAnthropic(base_url=base, api_key=key, model="claude-sonnet-5-5", max_tokens=CALL_TOKENS, max_retries=0).bind_tools([TOOL], tool_choice={"type": "tool", "name": "get_weather"}, extra_body={"temperature": 0}),
        ]
        for m in forced:
            call = m.invoke("What is the weather in Paris?").tool_calls[0]
            assert call["name"] == "get_weather"
            valid_call(call["args"], TOOL_SCHEMA)
        out = models[0].with_structured_output({"title": "weather", **SCHEMA}, method="json_schema", strict=True).invoke("Weather in Paris?")
        valid(out)

    # ---- Agent frameworks ----
    # (each takes a forced call to its end: the call the grammar holds to the tool's schema, the tool run with its arguments, the result sent back, and the model's reply, which is whatever the weights write, empty
    # included. The tool is TOOL_SCHEMA itself, or a model of it that the check reads off the wire: `Wire.held_to`. Every request is seeded and has the budget of a forced call)
    def round_trip(wire, calls):
        trips = wire.round_trips()
        assert trips and trips[0][0] == "get_weather", (trips, wire.bodies)
        args = json.loads(trips[0][1])
        print(f"     the call: {trips[0][0]}({args})")
        valid_call(args, TOOL_SCHEMA)
        assert trips[0][2] == "18 C", (trips, wire.bodies)
        assert calls and calls[0] == args, (calls, args)
        wire.held_to("get_weather", TOOL_SCHEMA)

    def agents_sdk(api):
        from agents import Agent, FunctionTool, ModelSettings, OpenAIChatCompletionsModel, OpenAIResponsesModel, RunConfig, Runner
        from agents.exceptions import ModelBehaviorError
        from openai import AsyncOpenAI
        from openai.types.shared import Reasoning

        wire, calls = Wire(), []

        async def get_weather(ctx, arguments):
            calls.append(json.loads(arguments))
            return "18 C"

        # (a tool of its schema as it is, not the one the SDK makes strict: `strict_json_schema` adds every property to `required` and `additionalProperties: false` to the schema)
        tool = FunctionTool(name="get_weather", description="Get the weather", params_json_schema=TOOL_SCHEMA, on_invoke_tool=get_weather, strict_json_schema=False)
        client = AsyncOpenAI(base_url=base + "/v1", api_key=key, max_retries=0, timeout=300, http_client=wire.async_client())
        if api == "chat":
            model_ = OpenAIChatCompletionsModel(model="m", openai_client=client)
            extra = {"extra_body": {**NOTHINK, "seed": SEED}}
        else:
            model_ = OpenAIResponsesModel(model="m", openai_client=client)
            extra = {"extra_body": {"seed": SEED}, "reasoning": Reasoning(effort="none")}
        agent = Agent(name="weather", instructions="Answer from the tool.", model=model_, tools=[tool],
                      model_settings=ModelSettings(tool_choice="get_weather", temperature=1.0, max_tokens=CALL_TOKENS, **extra))
        try:
            # (no tracing: the SDK sends its traces to OpenAI's servers)
            result = Runner.run_sync(agent, "What is the weather in Paris?", max_turns=4, run_config=RunConfig(tracing_disabled=True))
            assert isinstance(result.final_output, str), result
        except ModelBehaviorError as e:
            # (the reply that follows the tool's result is random characters that rarely end by themselves, and a Responses reply that fills its budget is `incomplete`, which the SDK raises for. The call, the
            # tool and the request that carried its result are what is held to, and they are read below off the wire)
            assert api == "responses" and "max_output_tokens" in str(e), e
        round_trip(wire, calls)

    @held
    def agents_sdk_chat_completions_forced_call_round_trip():
        agents_sdk("chat")

    @held
    def agents_sdk_responses_forced_call_round_trip():
        agents_sdk("responses")

    def llamaindex(streaming):
        import asyncio
        from typing import Literal

        from llama_index.core import set_global_tokenizer
        from llama_index.core.agent.workflow import FunctionAgent
        from llama_index.core.tools import FunctionTool
        from llama_index.llms.openai_like import OpenAILike
        from pydantic import BaseModel, Field

        # (the default counts a chat's tokens with tiktoken, which fetches its table from the Internet)
        set_global_tokenizer(lambda text: text.split())
        wire, calls = Wire(), []

        # (the schema the framework derives from this model is TOOL_SCHEMA with titles: `held_to` reads that off the wire)
        class Weather(BaseModel):
            city: Literal["Paris", "Rome"]
            days: int = Field(ge=1, le=9)

        # (a forced call holds the tool's schema, its required keys too: the tool takes both)
        def get_weather(city: str, days: int) -> str:
            calls.append({"city": city, "days": days})
            return "18 C"

        tool = FunctionTool.from_defaults(fn=get_weather, name="get_weather", description="Get the weather", fn_schema=Weather)
        llm = OpenAILike(model="m", api_base=base + "/v1", api_key=key, is_chat_model=True, is_function_calling_model=True, temperature=1.0, max_tokens=CALL_TOKENS, max_retries=0, timeout=300,
                         additional_kwargs={"seed": SEED, "extra_body": NOTHINK}, http_client=wire.sync_client(), async_http_client=wire.async_client())
        agent = FunctionAgent(tools=[tool], llm=llm, initial_tool_choice="get_weather", streaming=streaming)

        async def run():
            return await agent.run(user_msg="What is the weather in Paris?", max_iterations=4)

        result = asyncio.run(run())
        assert isinstance(str(result), str)
        round_trip(wire, calls)

    @held
    def llamaindex_streamed_required_call_in_long_chunks():
        # (#1006: LlamaIndex joins a streamed call from the first entry of each chunk's `tool_calls`; with `stream_interval` 64 the call's start and its arguments come in
        # one chunk, which it read as the start alone where the server sent them as two entries)
        import asyncio
        from typing import Literal

        from llama_index.core import set_global_tokenizer
        from llama_index.core.llms import ChatMessage
        from llama_index.core.tools import FunctionTool
        from llama_index.llms.openai_like import OpenAILike
        from pydantic import BaseModel, Field

        set_global_tokenizer(lambda text: text.split())

        # (TOOL_SCHEMA with titles, as `llamaindex` below makes it)
        class Weather(BaseModel):
            city: Literal["Paris", "Rome"]
            days: int = Field(ge=1, le=9)

        def get_weather(city: str, days: int) -> str:
            return "18 C"

        tool = FunctionTool.from_defaults(fn=get_weather, name="get_weather", description="Get the weather", fn_schema=Weather)
        llm = OpenAILike(model="m", api_base=base + "/v1", api_key=key, is_chat_model=True, is_function_calling_model=True, temperature=1.0, max_tokens=CALL_TOKENS, max_retries=0, timeout=300,
                         additional_kwargs={"seed": SEED, "extra_body": {**NOTHINK, "stream_interval": 64}})

        async def run():
            last = None
            async for r in await llm.astream_chat_with_tools([tool], chat_history=[ChatMessage(role="user", content="What is the weather in Paris?")], tool_required=True):
                last = r
            return last

        last = asyncio.run(run())
        calls = llm.get_tool_calls_from_response(last, error_on_no_tool_call=True)
        assert calls[0].tool_name == "get_weather", calls
        raw = last.message.additional_kwargs["tool_calls"][0].function.arguments
        print(f"     the call: {calls[0].tool_name}({raw})")
        valid_call(json.loads(raw), TOOL_SCHEMA)

    @held
    def llamaindex_function_agent_forced_call_round_trip():
        llamaindex(False)

    @held
    def llamaindex_function_agent_streamed_forced_call_round_trip():
        llamaindex(True)

    print(f"{len(failures)} failed" if failures else "all passed")
    sys.exit(len(failures))


main()
