"""
Druk-AI Demo Server — Flask version for cloud deployment.
Serves the demo UI and proxies streaming API calls to NVIDIA Nemotron 30B.
"""

import os
import json
from flask import Flask, Response, request, send_file

app = Flask(__name__)

API_KEY = os.environ.get(
    "NVIDIA_API_KEY",
    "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",
)
MODEL = "nvidia/nemotron-3-nano-30b-a3b"
BASE_URL = "https://integrate.api.nvidia.com/v1"

from openai import OpenAI

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


@app.route("/")
def index():
    return send_file("static/index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json()
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", 4096)
    temperature = body.get("temperature", 0.3)

    def generate():
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                top_p=1,
                max_tokens=max_tokens,
                extra_body={
                    "reasoning_budget": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                stream=True,
            )

            for chunk in completion:
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                content = delta.content
                finish = chunk.choices[0].finish_reason

                evt = {}
                if reasoning:
                    evt["reasoning_content"] = reasoning
                if content is not None:
                    evt["content"] = content
                if finish:
                    evt["finish_reason"] = finish

                if evt:
                    yield f"data: {json.dumps(evt)}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8899))
    app.run(host="0.0.0.0", port=port, debug=False)
