"""The Responses API's store off, as a server starts where the operator does not turn it on (`--responses-store` not given): a response says
`store: false`, a read of it by its id is 404 saying the store is off, and `previous_response_id` and `background` say the same.

    python tests/clients/store_off_check.py http://127.0.0.1:8352
"""
import sys

import requests

url = sys.argv[1].rstrip("/")
r = requests.post(f"{url}/v1/responses", json={"model": "m", "input": "Hi", "max_output_tokens": 4}, timeout=300)
assert r.status_code == 200, r.text
d = r.json()
assert d["store"] is False, d["store"]
g = requests.get(f"{url}/v1/responses/{d['id']}", timeout=60)
assert g.status_code == 404, g.text
c = requests.post(f"{url}/v1/responses", json={"model": "m", "input": "Again", "previous_response_id": d["id"]}, timeout=60)
assert c.status_code == 404 and "--responses-store 0" in c.json()["error"]["message"], c.text
b = requests.post(f"{url}/v1/responses", json={"model": "m", "input": "Hi", "background": True}, timeout=60)
assert b.status_code == 400 and "--responses-store 0" in b.json()["error"]["message"], b.text
print("PASS store_off_by_default")
