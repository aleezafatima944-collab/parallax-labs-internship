"""Call the running API and watch the Server-Sent Events arrive live.

First start the server in one terminal:   python -m uvicorn src.api:app --port 8000
Then, in a second terminal:
    python scripts/api_client_demo.py "Who was Auguste Rodin?"
    python scripts/api_client_demo.py --thread rodin "Who was Auguste Rodin?" "When was he born?"
    python scripts/api_client_demo.py --no-stream "What is anarchism?"      (one JSON answer)
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stream_demo import show  # noqa: E402  (prints events the same way as the local demo)


def read_events(response):
    """Yield (event name, data dictionary) from a Server-Sent Events response."""
    name = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: ") and name:
            yield name, json.loads(line[len("data: ") :])
        elif not line:
            name = None


def stream_question(client, base_url, question, thread) -> None:
    body = {"question": question, "thread_id": thread}
    with client.stream("POST", f"{base_url}/api/chat/stream", json=body) as response:
        if response.status_code != 200:
            response.read()
            print(f"  HTTP {response.status_code}: {response.text}")
            return

        def events():
            for name, data in read_events(response):
                if name == "start":
                    print(f"  (thread: {data['thread_id']})")
                else:
                    yield data

        show(events())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--thread", default="api-demo")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--no-stream", action="store_true", help="use POST /api/chat instead")
    args = parser.parse_args()

    with httpx.Client(timeout=120) as client:
        try:
            client.get(f"{args.url}/api/health").raise_for_status()
        except httpx.HTTPError:
            print(
                f"Cannot reach the API at {args.url}. Start it first: "
                f"python -m uvicorn src.api:app --port 8000"
            )
            return
        for question in args.questions:
            print(f"You: {question}")
            if args.no_stream:
                response = client.post(
                    f"{args.url}/api/chat", json={"question": question, "thread_id": args.thread}
                )
                print(f"  HTTP {response.status_code}")
                print(json.dumps(response.json(), indent=2, ensure_ascii=False))
            else:
                stream_question(client, args.url, question, args.thread)


if __name__ == "__main__":
    main()
