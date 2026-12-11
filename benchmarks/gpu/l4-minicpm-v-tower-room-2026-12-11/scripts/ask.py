#!/usr/bin/env python3
"""ask.py URL MODEL IMAGE: one chat request with the image (a data: URL) and a question, temperature 0, 48 new tokens; prints the prompt's tokens,
the answer and the seconds it took."""
import base64, json, sys, time, urllib.request

url, model, image = sys.argv[1], sys.argv[2], sys.argv[3]
data = base64.b64encode(open(image, "rb").read()).decode()
body = {
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        {"type": "text", "text": "Describe this picture in one sentence."},
    ]}],
    "temperature": 0,
    "max_tokens": 48,
}
t = time.time()
req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
print(json.dumps({"image": image.split("/")[-1], "prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"],
                  "seconds": round(time.time() - t, 2), "answer": r["choices"][0]["message"]["content"]}))
