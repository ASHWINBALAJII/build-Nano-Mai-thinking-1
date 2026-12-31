# the sandbox , runs inside docker and only knows a fixed list of actions
# it never sees the harness , the reward code that the trainer uses or the model , just {"action", "text"}
# stdlib only so the image needs no pip installs
import json
import math
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TEXT = 2000 # bytes , anything bigger is rejected
MAX_BODY = 8192

POSITIVE = {
    "good", "great", "amazing", "awesome", "excellent", "wonderful", "fantastic", "brilliant", "best",
    "love", "loved", "lovely", "beautiful", "fun", "funny", "enjoy", "enjoyed", "enjoyable", "delight",
    "delightful", "charming", "moving", "powerful", "perfect", "masterpiece", "superb", "fresh", "smart",
    "heartwarming", "touching", "entertaining", "gorgeous", "compelling", "remarkable", "nice", "happy",
    "solid", "clever", "engaging", "witty", "warm", "sweet", "terrific", "stunning", "impressive",
}
NEGATIVE = {
    "bad", "worst", "awful", "terrible", "boring", "dull", "stupid", "waste", "mess", "messy", "poor",
    "horrible", "hate", "hated", "ugly", "weak", "flat", "lame", "tedious", "annoying", "disappointing",
    "dumb", "pointless", "bland", "mediocre", "sloppy", "stale", "rubbish", "unfunny", "predictable",
    "forgettable", "tiresome", "superficial", "pretentious", "contrived", "clumsy", "sad", "fails",
}

def score_sentiment(text):
    words = re.findall(r"[a-z']+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    # +1 if more positive words , -1 if more negative , 0 if tied (or none)
    reward = float(max(-1, min(1, pos - neg)))
    return {"reward": reward, "details": {"positive_terms": pos, "negative_terms": neg, "num_words": len(words)}}

# the allowlist , anything not in here is refused
ACTIONS = {"score_sentiment": score_sentiment}


class Handler(BaseHTTPRequestHandler):
    server_version = "sandbox/1.0"

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args): # keep the logs quiet
        pass

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "actions": sorted(ACTIONS)})
        self._send(404, {"success": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/run":
            return self._send(404, {"success": False, "error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {"success": False, "error": "body too big or empty"})
        try:
            body = json.loads(self.rfile.read(n))
        except Exception:
            return self._send(400, {"success": False, "error": "bad json"})
        if not isinstance(body, dict):
            return self._send(400, {"success": False, "error": "body must be an object"})
        action, text = body.get("action"), body.get("text")
        if action not in ACTIONS:
            return self._send(403, {"success": False, "error": f"action not allowed: {action!r}"})
        if not isinstance(text, str) or len(text.encode()) > MAX_TEXT:
            return self._send(400, {"success": False, "error": "text must be a string under 2000 bytes"})
        try:
            out = ACTIONS[action](text)
        except Exception as e:
            return self._send(500, {"success": False, "error": f"action crashed: {type(e).__name__}"})
        if not math.isfinite(out["reward"]):
            return self._send(500, {"success": False, "error": "reward not finite"})
        self._send(200, {"success": True, **out})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8100
    host = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0" # 0.0.0.0 inside docker , docker maps it to 127.0.0.1 outside
    print(f"[sandbox] listening on {host}:{port} , actions: {sorted(ACTIONS)}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
