import asyncio
import json

import json5
from loguru import logger
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

DEFAULT_MODEL = "gpt-4o-mini"
REQUEST_TIMEOUT_SECONDS = 600


class LLM:
    _instance = None
    _initialized = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_name="gpt-4o-mini"):
        if model_name != DEFAULT_MODEL:
            raise ValueError(f"Unsupported model type: {model_name}")

        if LLM._initialized:
            return

        self.model_name = model_name
        self.client = AsyncOpenAI(
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )
        LLM._initialized = True
        logger.debug("LLM-based reader client initialized, model: {}", self.model_name)

    async def generate_response(self, system_prompt, user_prompt, try_max_times=5):
        if not isinstance(try_max_times, int) or try_max_times < 1:
            raise ValueError("try_max_times must be a positive integer")

        def log_retry(retry_state):
            logger.warning(
                "OpenAI API call failed (attempt {}/{}); retrying: {}",
                retry_state.attempt_number,
                try_max_times,
                retry_state.outcome.exception(),
            )

        @retry(
            stop=stop_after_attempt(try_max_times),
            wait=wait_exponential(multiplier=1, min=4, max=10),
            before_sleep=log_retry,
            reraise=True,
        )
        async def call_api():
            completion = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )

            if not completion.choices:
                raise ValueError("OpenAI API returned no choices")

            response = completion.choices[0].message.content
            if not isinstance(response, str) or not response.strip():
                raise ValueError("OpenAI API returned empty content")

            return self.wash_data(self._parse_json_response(response))

        try:
            result = await call_api()
        except Exception:
            logger.exception(
                "OpenAI API call failed after {} attempt(s), model={}",
                try_max_times,
                self.model_name,
            )
            raise

        return result

    def wash_data(self, json_response):
        if isinstance(json_response, list):
            return json_response

        if not isinstance(json_response, dict):
            return json_response

        if any(key in json_response for key in ("emotion_value", "question", "summary")):
            return [json_response]

        if "questions" in json_response:
            return json_response["questions"]

        if "events" in json_response:
            return json_response["events"]

        return json_response

    @staticmethod
    def _parse_json_response(response):
        response = LLM._strip_code_fence(response)

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            try:
                return json5.loads(response)
            except Exception as error:
                raise ValueError("OpenAI API response is not valid JSON") from error

    @staticmethod
    def _strip_code_fence(response):
        response = response.strip()
        if not response.startswith("```"):
            return response

        response = response[3:]
        if response.lower().startswith("json"):
            response = response[4:]

        response = response.strip()
        if response.endswith("```"):
            response = response[:-3]

        return response.strip()


async def main():
    llm = LLM()
    print("base_url:", llm.client.base_url)
    print("api_key", llm.client.api_key)
    system_prompt = """
You are good at tarvel plan making. please return with json format."""

    user_prompt = """
Please give a plan for flying to Budapase from Oct.23, to Oct.29, and back to China. Note return with the format:
```json
{"plan":"xxx"}
```
"""

    response = await llm.generate_response(system_prompt=system_prompt, user_prompt=user_prompt)

    print(response)


if __name__ == "__main__":
    asyncio.run(main())
