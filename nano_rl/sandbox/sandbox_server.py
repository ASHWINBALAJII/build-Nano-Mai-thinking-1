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

# words that flip the next few words ("not good" is negative , "not bad" is positive)
NEGATORS = {"not", "no", "never", "n't", "nothing", "hardly", "neither", "nor", "without"}
# filler words , ignored when checking for repetition
STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "is", "was", "are",
    "were", "be", "it", "its", "it's", "this", "that", "as", "by", "from", "so", "his", "her", "their", "they",
    "he", "she", "you", "i", "we", "s", "'s", "than", "then", "more", "most", "very", "just", "one", "all",
}

def score_sentiment(text):
    words = re.findall(r"[a-z']+", text.lower())
    pos, neg, negated = set(), set(), 0
    for i, w in enumerate(words):
        if w not in POSITIVE and w not in NEGATIVE:
            continue
        flip = any(words[j] in NEGATORS for j in range(max(0, i - 2), i))
        negated += flip
        is_pos = (w in POSITIVE) != flip
        (pos if is_pos else neg).add(w) # a set , so saying "best" five times counts once
    # two different positive words for the full +1 , so one magic word isnt enough
    sentiment = max(-1.0, min(1.0, (len(pos) - len(neg)) / 2))

    # repetition: share of content words that are repeats ("best of the best" -> high)
    content = [w for w in words if w not in STOP and len(w) > 1]
    repetition = 1 - len(set(content)) / len(content) if content else 1.0
    diversity = max(0.0, 1 - 2 * repetition) # 0 repeats -> 1 , half repeats -> 0
    # positive text only gets credit if it isnt repetitive , too short = no credit
    reward = sentiment * diversity if sentiment > 0 else sentiment
    if len(content) < 3:
        reward = min(reward, 0.0)
    return {"reward": round(reward, 4), "details": {
        "positive_terms": len(pos), "negative_terms": len(neg), "negated": negated,
        "num_words": len(words), "repetition": round(repetition, 4), "diversity": round(diversity, 4),
        "sentiment": sentiment, "version": 2}}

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
