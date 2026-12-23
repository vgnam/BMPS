"""LLM and VLM access through LiteLLM."""

import base64
import io
import time
from dataclasses import dataclass

import litellm
from PIL import Image


@dataclass
class Usage:
    """Cumulative cost of one model."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class ChatModel:
    """A chat model that answers single-turn prompts, optionally with images.

    ``query`` is safe to call from several threads. It does not update
    ``usage``; pass its result to ``record`` from the main thread.
    """

    def __init__(
        self,
        name,
        temperature,
        max_attempts,
        retry_delay,
        api_key=None,
        api_base=None,
        timeout=60,
    ):
        self.name = name
        self.temperature = temperature
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.credentials = {}
        if api_key is not None:
            self.credentials["api_key"] = api_key
        if api_base is not None:
            self.credentials["api_base"] = api_base
        self.usage = Usage()

    def query(self, prompt, images=()):
        """Return the reply, or raise RuntimeError after ``max_attempts`` failures."""
        content = prompt
        if images:
            content = [{"type": "text", "text": prompt}]
            content.extend(
                {"type": "image_url", "image_url": {"url": encode_image(image)}}
                for image in images
            )

        for attempt in range(1, self.max_attempts + 1):
            try:
                start = time.time()
                response = litellm.completion(
                    model=self.name,
                    messages=[{"role": "user", "content": content}],
                    temperature=self.temperature,
                    timeout=self.timeout,
                    **self.credentials,
                )
                text = response.choices[0].message.content
                if not text:
                    raise ValueError("empty reply")
                usage = getattr(response, "usage", None)
                return Reply(
                    text=text,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    seconds=time.time() - start,
                )
            except Exception as error:
                print(f"[{self.name}] attempt {attempt}/{self.max_attempts}: {error}")
                if attempt == self.max_attempts:
                    raise RuntimeError(f"No reply from {self.name}") from error
                time.sleep(self.retry_delay)

    def record(self, reply):
        self.usage.calls += 1
        self.usage.prompt_tokens += reply.prompt_tokens
        self.usage.completion_tokens += reply.completion_tokens
        self.usage.seconds += reply.seconds


def encode_image(image):
    """Encode an RGB uint8 array as a PNG data URL."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{data}"
