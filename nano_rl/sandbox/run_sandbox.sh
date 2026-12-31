#!/bin/bash
# starts the sandbox. docker if its installed (locked down) , otherwise a plain local process for testing
# usage: sandbox/run_sandbox.sh [port]
cd "$(dirname "$0")"
PORT=${1:-8100}
if command -v docker > /dev/null && docker info > /dev/null 2>&1; then
  docker build -q -t mai-sandbox . > /dev/null
  docker rm -f mai-sandbox > /dev/null 2>&1
  # read only fs , no linux capabilities , no privilege escalation , small cpu / mem / process limits ,
  # port only reachable from this machine
  exec docker run --rm --name mai-sandbox \
    --read-only --cap-drop ALL --security-opt no-new-privileges \
    --memory 128m --cpus 0.5 --pids-limit 64 \
    -p 127.0.0.1:$PORT:8100 mai-sandbox
else
  echo "[sandbox] docker not found , running as a local process (no isolation)"
  exec ${PY:-python} -u sandbox_server.py $PORT 127.0.0.1
fi
