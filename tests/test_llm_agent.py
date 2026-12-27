from pathlib import Path
from types import SimpleNamespace

import pytest

from self_evolving_harness import SprayEnv, TaskConfig
from self_evolving_harness.llm_agent import Memory, parse_command, run_llm

PROMPT = Path(__file__).parent.parent / "prompts" / "epoch_6.md"


class FakeClient:
    """Replays scripted replies and records what the model would have been sent."""

    def __init__(self, replies):
        self.replies, self.requests = iter(replies), []
        self.responses = self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(output_text=next(self.replies),
                               usage=SimpleNamespace(input_tokens=10, output_tokens=2))


def sent_text(request):
    return " ".join(part.get("text", "") for part in request["input"][-1]["content"])


@pytest.mark.parametrize(("text", "want"), [
    ('{"cmd":"L","n":2}', {"cmd": "L", "n": 2}),
    ('Sure:\n```json\n{"cmd":"SUBMIT"}\n```', {"cmd": "SUBMIT"}),
    ("no json", None), ("{broken}", None), ('{"n": 1}', None),
])
def test_parse_command(text, want):
    assert parse_command(text) == want


def test_model_is_told_what_its_tools_did():
    """Regression: tool results used to be computed, logged and never sent."""
    client = FakeClient(['{"cmd":"PROBE"}', '{"cmd":"MOVE","dir":"F","dist":5}',
                         '{"cmd":"STRIPE","dir":"R","max_m":0.3}', "hmm", '{"cmd":"SUBMIT"}'])
    result = run_llm(SprayEnv("beam", TaskConfig(max_turns=10)), "fake", PROMPT, client=client)
    assert '"probe"' in sent_text(client.requests[1])
    assert '"obstacle ahead"' in sent_text(client.requests[2])
    assert '"stripe"' in sent_text(client.requests[3])
    assert result["score"]["terminated"] == "submitted"
    assert result["usage"] == {"calls": 5, "input_tokens": 50, "output_tokens": 10}


def test_memory_folds_in_blocks():
    m = Memory(window=2)
    for i in range(4):
        m.add({"role": "user", "content": f"u{i}"}, f"a{i}", f"s{i}")
    msgs = m.messages({"role": "user", "content": "now"})
    assert "s0\ns1" in msgs[0]["content"]
    assert [x["content"] for x in msgs[2:]] == ["u2", "a2", "u3", "a3", "now"]
