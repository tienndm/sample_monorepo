from __future__ import annotations

import os
import unittest

from dotenv import load_dotenv
from litellm import CompletionMessage
from litellm import LiteLLMEmbeddingInput
from litellm import LiteLLMInput
from litellm import LiteLLMService
from litellm import LiteLLMSetting
from litellm import MessageRole

load_dotenv()

LITELLM__URL = os.getenv('LITELLM__URL')
LITELLM__TOKEN = os.getenv('LITELLM__TOKEN')
LITELLM__MODEL = os.getenv('LITELLM__MODEL')
LITELLM__FREQUENCY_PENALTY = os.getenv('LITELLM__FREQUENCY_PENALTY')
LITELLM__N = os.getenv('LITELLM__N')
LITELLM__PRESENCE_PENALTY = os.getenv('LITELLM__PRESENCE_PENALTY')
LITELLM__TEMPERATURE = os.getenv('LITELLM__TEMPERATURE')
LITELLM__TOP_P = os.getenv('LITELLM__TOP_P')
LITELLM__MAX_COMPLETION_TOKENS = os.getenv('LITELLM__MAX_COMPLETION_TOKENS')

LITELLM__EMBEDDING_MODEL = os.getenv('LITELLM__EMBEDDING_MODEL')
LITELLM__ENCODING_FORMAT = os.getenv('LITELLM__ENCODING_FORMAT', 'float')


class TestLiteLLMService(unittest.TestCase):
    def setUp(self):
        if not all([LITELLM__URL, LITELLM__TOKEN, LITELLM__MODEL]):
            self.skipTest('LiteLLM credentials not available')

        self.llm_setting = LiteLLMSetting(
            url=LITELLM__URL,  # type: ignore
            token=LITELLM__TOKEN,  # type: ignore
            model=LITELLM__MODEL,  # type: ignore
            frequency_penalty=LITELLM__FREQUENCY_PENALTY,  # type: ignore
            n=LITELLM__N,  # type: ignore
            temperature=LITELLM__TEMPERATURE,  # type: ignore
            presence_penalty=LITELLM__PRESENCE_PENALTY,  # type: ignore
            top_p=LITELLM__TOP_P,  # type: ignore
            max_completion_tokens=LITELLM__MAX_COMPLETION_TOKENS,  # type: ignore
            embedding_model=LITELLM__EMBEDDING_MODEL,  # type: ignore
            encoding_format=LITELLM__ENCODING_FORMAT,  # type: ignore
        )  # type: ignore

        self.litellm = LiteLLMService(settings=self.llm_setting)

    def test_rewrite(self) -> None:
        message: list[CompletionMessage] = [
            CompletionMessage(
                role=MessageRole.SYSTEM,
                content='You are helpful chatbot assistant for Sun* Asterisk company., Your task is rewrite query from user to more clearly understanding',
            ),
            CompletionMessage(
                role=MessageRole.USER,
                content='Tôi làm ở Sun*',
            ),
        ]

        result = self.litellm.process(
            inputs=LiteLLMInput(
                message=message,
            ),
        )
        print(result)

    def test_embedding(self):
        embedding_input = LiteLLMEmbeddingInput(
            input='Hello, world! This is a test text for embedding.',
            encoding_format=LITELLM__ENCODING_FORMAT,
            count_tokens=True,
            embedding_model=LITELLM__EMBEDDING_MODEL,
        )

        print('Embedding input models created successfully!')
        print(f'Single text input: {embedding_input.input}')

        result = self.litellm.embedding(embedding_input)
        print(result)
