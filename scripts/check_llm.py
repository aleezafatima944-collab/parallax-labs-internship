"""Quick check that the Groq API key works and the model answers."""

import os
import time

from dotenv import load_dotenv
from groq import APIConnectionError, AuthenticationError, Groq, RateLimitError

load_dotenv()


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    client = Groq(api_key=api_key, timeout=30.0)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in five words."}],
            max_completion_tokens=1000,
            reasoning_effort="low",
        )
    except AuthenticationError:
        print("The API key was rejected. Check GROQ_API_KEY in your .env file.")
        return
    except RateLimitError:
        print("Rate limit reached. Wait a minute and try again.")
        return
    except APIConnectionError:
        print("Could not reach Groq. Check your internet connection.")
        return
    seconds = time.perf_counter() - start

    choice = response.choices[0]
    print(f"Model: {response.model}")
    print(f"Reply: {choice.message.content}")
    print(f"Finished because: {choice.finish_reason}")
    print(f"Tokens: {response.usage.prompt_tokens} in, {response.usage.completion_tokens} out")
    print(f"Time: {seconds:.2f} seconds")
    if not choice.message.content:
        print("The reply is empty. Raise max_completion_tokens and run again.")


if __name__ == "__main__":
    main()
