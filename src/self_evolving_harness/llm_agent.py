"""A vision-language model as the spray operator (OpenAI Responses API).

The conversation keeps the last 6-12 turns in full (images included) and folds
older ones into one text line each. Folding happens in blocks, so the prefix is
stable between folds and prompt caching keeps working.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path

from .env import SprayEnv

WINDOW = 6


def parse_command(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        cmd = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    return cmd if isinstance(cmd, dict) and "cmd" in cmd else None


def observation_text(obs: dict) -> str:
    """Everything the model is told in words, including what its tools reported."""
    keep = {k: v for k, v in obs.items() if k not in ("image", "frames", "terminated")}
    return (f"Observation after your last command: {json.dumps(keep)}\n"
            "Next command (one JSON object):")


def _image(img) -> dict:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "input_image", "image_url": f"data:image/png;base64,{data}"}


def _text(text: str) -> dict:
    return {"type": "input_text", "text": text}


def user_message(turn: int, obs: dict, in_between: int = 3) -> dict:
    content, frames = [], obs["frames"]
    if len(frames) > 1 and in_between:
        pick = [frames[round(i * (len(frames) - 1) / in_between)] for i in range(in_between)]
        content += [_text("Frames captured during your last command, in order:"),
                    *map(_image, pick)]
    content += [_text(f"Turn {turn}. Current view below. {observation_text(obs)}"),
                _image(obs["image"])]
    return {"role": "user", "content": content}


class Memory:
    def __init__(self, window: int = WINDOW):
        self.window, self.recent, self.folded = window, [], []

    def add(self, user: dict, reply: str, summary: str):
        self.recent.append((user, {"role": "assistant", "content": reply}, summary))

    def messages(self, user: dict) -> list[dict]:
        if len(self.recent) >= 2 * self.window:
            self.folded += [s for *_, s in self.recent[: self.window]]
            self.recent = self.recent[self.window:]
        out = []
        if self.folded:
            log = "Earlier turns (summary, oldest first):\n" + "\n".join(self.folded)
            out += [{"role": "user", "content": log}, {"role": "assistant", "content": "Noted."}]
        for u, a, _ in self.recent:
            out += [u, a]
        return [*out, user]


def run_llm(env: SprayEnv, model: str, prompt: str | Path, seed: int = 0, effort: str = "medium",
            client=None, verbose: bool = False) -> dict:
    """Play one episode. Returns the score plus token usage and the action log."""
    if client is None:
        from openai import OpenAI  # reads OPENAI_API_KEY from the environment
        client = OpenAI(max_retries=8)
    system = Path(prompt).read_text()
    obs, memory = env.reset(seed), Memory()
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    # Unparseable replies cost a call but not a turn, so the number of calls is capped.
    for call in range(env.cfg.max_turns + 10):
        if env.done:
            break
        user = user_message(call, obs)
        t0 = time.perf_counter()
        r = client.responses.create(model=model, instructions=system, input=memory.messages(user),
                                    reasoning={"effort": effort}, store=False)
        thinking = time.perf_counter() - t0
        usage["calls"] += 1
        usage["input_tokens"] += r.usage.input_tokens
        usage["output_tokens"] += r.usage.output_tokens
        cmd = parse_command(r.output_text)
        if cmd is None:
            memory.add(user, r.output_text, f"turn {call}: unparseable reply")
            continue
        obs, _, _ = env.step(cmd, decision_s=thinking)
        summary = (f"turn {call}: {json.dumps(cmd)} -> distance={obs['distance_m']} "
                   f"{json.dumps(obs['feedback'])}")
        memory.add(user, r.output_text, summary)
        if verbose:
            print(summary, flush=True)
    if not env.done:
        env.step({"cmd": "SUBMIT"}, decision_s=0)
    return {"score": env.score(), "usage": usage, "log": env.log}
