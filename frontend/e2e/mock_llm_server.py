"""Tiny OpenAI-compatible mock endpoint for the Playwright UI test.

This is a software test double. It is not a model and its outputs are not
empirical results.
"""

import json

from fastapi import FastAPI, Request

app = FastAPI()


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    text = " ".join(str(message.get("content", "")) for message in body.get("messages", []))
    if "Propose zero to five rules" in text:
        content = json.dumps(
            {
                "rules": [
                    {
                        "text": "State codes are written in upper case.",
                        "applicability": "state column",
                        "exceptions": [],
                        "supporting_ids": [],
                    }
                ]
            }
        )
    elif "Check a candidate data-cleaning rule" in text:
        content = '{"status":"pass","counterexample_ids":[],"conflicting_rule_ids":[],"changed_value_ids":[],"reason":"mock check"}'
    elif "Check whether a candidate data-cleaning rule" in text:
        content = '{"status":"pass","changed_value_ids":[],"reason":"mock check"}'
    elif "State whether they support" in text:
        content = '{"mode":"aligned","repair":"AL","evidence":[],"justification":"mock mediation","dkb_interpretation":null,"cl_pattern":null,"disagreement":null}'
    elif "data cleaning mediator" in text:
        content = '{"mode":"aligned","decision":"AL","reasoning":"mock mediation","confidence":0.9}'
    elif "Proposed repair" in text and "decision" in text:
        content = '{"decision":"accept"}'
    else:
        content = '{"repair":"AL","evidence":["e2e-al"]}'
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", "mock-model"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
