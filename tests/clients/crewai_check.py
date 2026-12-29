#!/usr/bin/env python3
"""CrewAI against `glyd serve` on a random model: three agents at work at once, each with a typed answer, and a fourth that reads theirs; an agent whose tool is called; and the server's errors in its words
(frameworks_check.py says what the servers are; scripts/ci_serve_frameworks.sh runs both). In an environment of its own: CrewAI holds the OpenAI SDK at an older major release.

    python3 tests/clients/crewai_check.py URL --key-file FILE --busy URL

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import importlib.metadata
import os
import tempfile
import threading

# (before CrewAI is loaded: no telemetry, no traces, no question about them, no look for a newer version; what it keeps goes to a folder of this run)
home = tempfile.TemporaryDirectory()
os.environ.update(CREWAI_DISABLE_TELEMETRY="true", CREWAI_DISABLE_TRACKING="true", OTEL_SDK_DISABLED="true", CREWAI_TRACING_ENABLED="false", CREWAI_DISABLE_VERSION_CHECK="true", CREWAI_STORAGE_DIR=home.name,
                  HOME=home.name)

from typing import Literal

from crewai import LLM, Agent, Crew, Process, Task
from crewai.hooks import register_before_llm_call_hook, unregister_before_llm_call_hook
from crewai.tools import tool
from crewai.utilities.exceptions.context_window_exceeding_exception import LLMContextLengthExceededError
from pydantic import BaseModel

from held import CITIES, LIMITED, LONG, NOTHINK, QUEUE_FULL, RATE_LIMIT, SEED, TOKENS, TOO_LONG, WRONG_KEY, Busy, check, done, refused, spend


class Weather(BaseModel):
    city: Literal["Paris", "Rome", "Oslo"]
    days: Literal[1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--busy", required=True)
    a = ap.parse_args()
    base, busy = a.base.rstrip("/"), a.busy.rstrip("/")
    with open(a.key_file) as f:
        key = f.read().strip()
    print(", ".join(f"{p} {importlib.metadata.version(p)}" for p in ("crewai", "openai")))

    def llm(base=base, key=key, extra=None, **k):
        # (`context_window_size`: CrewAI takes a model it does not know to have 8,192 tokens)
        return LLM(model="openai/glyd", base_url=base + "/v1", api_key=key, max_retries=0, timeout=300, context_window_size=4096, **{"max_tokens": TOKENS, "temperature": 1.0, "seed": SEED, **k},
                   additional_params={"extra_body": {**NOTHINK, **(extra or {})}})

    def agent(role, model, **k):
        return Agent(role=role, goal="Say the weather", backstory="You read the sky.", llm=model, verbose=False, max_retry_limit=0, **k)

    @check
    def crewai_three_agents_at_once_and_one_that_reads_them():
        # (each agent's reply is a document of the type, which the grammar holds: CrewAI refuses an empty reply, and random weights write one now and then)
        at_once = [Task(description=f"The weather in {c}", expected_output="the weather", agent=agent(f"{c} reporter", llm(response_format=Weather)), async_execution=True) for c in CITIES]
        last = Task(description="Sum up the weather", expected_output="the weather", agent=agent("Editor", llm(response_format=Weather)), context=at_once)
        # (the three requests go out when all three are ready to: made one after another, the first would wait here until the gate breaks, and the check fails)
        gate = threading.Barrier(len(at_once))
        roles = {t.agent.role for t in at_once}

        def together(context):
            if context.agent and context.agent.role in roles:
                roles.discard(context.agent.role)
                gate.wait(60)

        register_before_llm_call_hook(together)
        try:
            out = Crew(agents=[t.agent for t in at_once] + [last.agent], tasks=at_once + [last], process=Process.sequential, verbose=False, tracing=False).kickoff()
        finally:
            unregister_before_llm_call_hook(together)
        assert not roles and not gate.broken, f"not at once: {roles}"
        assert len(out.tasks_output) == 4, out
        for t in out.tasks_output:
            Weather.model_validate_json(t.raw)
        assert out.token_usage.successful_requests == 4 and out.token_usage.completion_tokens > 0, out.token_usage

    @check
    def crewai_an_agents_tool_is_called():
        got = []

        @tool("get_weather", result_as_answer=True)
        def get_weather(city: Literal["Paris", "Rome", "Oslo"], days: Literal[1, 2, 3]) -> str:
            """Get the weather"""
            got.append((city, days))
            return "18 C"

        # (CrewAI always sends `tool_choice: "auto"`, so that a call is made whatever the weights are it is set in the request's own body)
        task = Task(description="The weather in Paris", expected_output="the weather", agent=agent("Reporter", llm(extra={"tool_choice": "required"}), tools=[get_weather]))
        out = Crew(agents=[task.agent], tasks=[task], verbose=False, tracing=False).kickoff()
        assert out.raw == "18 C" and len(got) == 1 and got[0][0] in CITIES and got[0][1] in (1, 2, 3), (out, got)

    @check
    def crewai_errors():
        def one(model, text="Hi", **k):
            task = Task(description=text, expected_output="a word", agent=agent("Reporter", model, **k))
            return Crew(agents=[task.agent], tasks=[task], verbose=False, tracing=False).kickoff()

        refused(lambda: one(llm(key="wrong", max_tokens=8)), WRONG_KEY)
        assert isinstance(refused(lambda: llm(max_tokens=8).call(LONG), TOO_LONG), LLMContextLengthExceededError)
        # (an agent told not to shorten its messages ends the program: CrewAI 1.15.56 raises a SystemExit of its own words, `Context length exceeded`, and the server's are in its log alone)
        try:
            one(llm(max_tokens=8), LONG, respect_context_window=False)
            raise AssertionError("answered")
        except (SystemExit, LLMContextLengthExceededError) as e:
            assert "context length" in str(e).lower(), e
            print(f"     400 in an agent: {type(e).__name__}: {e}")
        with Busy(busy):
            refused(lambda: one(llm(busy, "none", max_tokens=8)), QUEUE_FULL)
        spend(busy)
        refused(lambda: one(llm(busy, LIMITED, max_tokens=8)), RATE_LIMIT)

    done()


main()
