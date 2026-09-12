import json
from typing import Union

from loguru import logger

from online_writing.common.llm import get_chat_model
from online_writing.common.utils import parse_json_response, parse_yaml_response
from online_writing.config.config import Config


class PromptManager:
    def __init__(self, prompt_folder_path: str):
        self.prompt_folder_path = prompt_folder_path.rstrip("/")
        self.llm_model_name = Config.llm_model_name
        self.temperature = Config.temperature
        self.max_retries = Config.max_retries
        self._prompt_template_cache: dict[str, str] = {}

    def chat_with_llm(self, prompt: str) -> str:
        llm = get_chat_model(self.llm_model_name, self.temperature)
        res = llm.invoke(prompt, timeout=600)
        return res.content

    async def async_chat_with_llm(self, prompt: str) -> str:
        llm = get_chat_model(self.llm_model_name, self.temperature)
        res = await llm.ainvoke(prompt)
        return res.content

    def create_prompt(self, prompt_file_name: str, prompt_inputs: Union[list[str], str]) -> str:
        prompt_file_name = prompt_file_name.removesuffix(".txt")
        prompt_file_path = f"{self.prompt_folder_path}/{prompt_file_name}.txt"

        if isinstance(prompt_inputs, str):
            prompt_inputs = [prompt_inputs]

        prompt_inputs = [str(input) for input in prompt_inputs]

        prompt = self._prompt_template_cache.get(prompt_file_name)
        if prompt is None:
            with open(prompt_file_path, encoding="utf-8") as f:
                prompt = f.read()
            self._prompt_template_cache[prompt_file_name] = prompt

        for i, input in enumerate(prompt_inputs):
            prompt = prompt.replace(f"!<INPUT {i}>!", input)

        if "<commentblockmarker>###</commentblockmarker>" in prompt:
            prompt = prompt.split("<commentblockmarker>###</commentblockmarker>")[-1]

        tokens = prompt.split(" ")
        if len(tokens) > Config.max_context_length:
            tokens = tokens[-Config.max_context_length :]
        prompt = " ".join(tokens)

        return prompt

    def chat_and_parse(
        self,
        prompt_file_name: str,
        prompt_inputs: Union[list[str], str],
        json_response: bool = False,
        required_keys: Union[list[str], None] = None,
        yaml_response: bool = False,
    ) -> Union[list, dict, str]:
        prompt = self.create_prompt(prompt_file_name, prompt_inputs)

        for i in range(self.max_retries):
            try:
                response = self.chat_with_llm(prompt)
            except Exception:
                raise Exception

            if not response:
                continue

            if json_response:
                try:
                    response = parse_json_response(response)
                    if not response:
                        continue
                    if required_keys:
                        missing_keys = [key for key in required_keys if key not in response]
                        if missing_keys:
                            logger.warning(
                                "LLM response missing required keys: prompt={}, missing_keys={}, attempt={}/{}",
                                prompt_file_name,
                                missing_keys,
                                i + 1,
                                self.max_retries,
                            )
                            continue
                except json.JSONDecodeError as e:
                    logger.warning(
                        "Failed to parse JSON response: prompt={}, response_type={}, attempt={}/{}: {}",
                        prompt_file_name,
                        type(response).__name__,
                        i + 1,
                        self.max_retries,
                        e,
                    )
                    continue

            if yaml_response:
                try:
                    response = parse_yaml_response(response)
                except Exception as e:
                    logger.warning(
                        "Failed to parse YAML response: prompt={}, response_type={}, attempt={}/{}: {}",
                        prompt_file_name,
                        type(response).__name__,
                        i + 1,
                        self.max_retries,
                        e,
                    )
                    continue

            return response

        logger.error(
            "LLM response validation failed after {} attempts: prompt={}",
            self.max_retries,
            prompt_file_name,
        )
        return {}

    async def async_chat_and_parse(
        self,
        prompt_file_name: str,
        prompt_inputs: Union[list[str], str],
        json_response: bool = False,
        required_keys: Union[list[str], None] = None,
        yaml_response: bool = False,
    ) -> Union[list, dict, str, None]:
        prompt = self.create_prompt(prompt_file_name, prompt_inputs)

        for i in range(self.max_retries):
            response = await self.async_chat_with_llm(prompt)

            if not response:
                continue

            if json_response:
                try:
                    response = parse_json_response(response)
                    if not response:
                        continue
                    if required_keys:
                        missing_keys = [key for key in required_keys if key not in response]
                        if missing_keys:
                            logger.warning(
                                "LLM response missing required keys: prompt={}, missing_keys={}, attempt={}/{}",
                                prompt_file_name,
                                missing_keys,
                                i + 1,
                                self.max_retries,
                            )
                            continue
                except json.JSONDecodeError as e:
                    logger.warning(
                        "Failed to parse JSON response: prompt={}, response_type={}, attempt={}/{}: {}",
                        prompt_file_name,
                        type(response).__name__,
                        i + 1,
                        self.max_retries,
                        e,
                    )
                    continue

            if yaml_response:
                try:
                    response = parse_yaml_response(response)
                except Exception as e:
                    logger.warning(
                        "Failed to parse YAML response: prompt={}, response_type={}, attempt={}/{}: {}",
                        prompt_file_name,
                        type(response).__name__,
                        i + 1,
                        self.max_retries,
                        e,
                    )
                    continue

            return response

        logger.error(
            "LLM response validation failed after {} attempts: prompt={}",
            self.max_retries,
            prompt_file_name,
        )
        return {}


prompt_manager = PromptManager(Config.prompt_folder)


if __name__ == "__main__":
    response = prompt_manager.chat_and_parse(
        "test.txt",
        prompt_inputs=[
            "teacher",
            "How to help students learn basic health knowledge properly?",
            "Return JSON only with key answer.",
        ],
        json_response=True,
        required_keys=["answer"],
    )
    logger.info(
        "Prompt manager test completed: answer_present={}",
        bool(response.get("answer")),
    )
    logger.info(response.get("answer"))
