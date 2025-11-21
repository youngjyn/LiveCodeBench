import os
from time import sleep
import json
from collections import defaultdict
import re
try:
    import openai
    from openai import OpenAI
    from openai import AsyncOpenAI
except ImportError as e:
    pass

from lcb_runner.lm_styles import LMStyle
from lcb_runner.runner.base_runner import BaseRunner
from typing import Optional

import asyncio 
from time import sleep

from inspect import signature

def split_args(func, kwargs) -> tuple[dict, dict]:
    sig = signature(func)
    accepted_params = set(sig.parameters.keys())

    accepted_args = {}
    extra_args = {}

    for key, value in kwargs.items():
        if key in accepted_params:
            accepted_args[key] = value
        else:
            extra_args[key] = value

    return accepted_args, extra_args

class MidmRunner(BaseRunner):

    client = AsyncOpenAI(
        api_key=os.getenv("MODEL_API_KEY"),
        base_url=os.getenv("MODEL_ENDPOINT")
    )
    def __init__(self, args, model):
        super().__init__(args, model)
        
        self.args = args
        self.model_style = self.model.model_style

        self.model_gen_kwargs = json.loads(self.args.model_gen_kwargs)       

        if self.model_style == LMStyle.MidmAPIChat:
            accepted_args, extra_args = split_args(self.client.chat.completions.create, self.model_gen_kwargs)
            
            self.client_kwargs = {
                "n": self.args.repeat,
                "timeout": self.args.model_timeout,
                "seed": self.args.seed,
                "extra_body": accepted_args,
            }
        else:
            accepted_args, extra_args = split_args(self.client.responses.create, self.model_gen_kwargs)
            
            self.client_kwargs = {
                "timeout": self.args.model_timeout,
                "extra_body": accepted_args,
            }
        self.usage_data = {}
        
        
    async def _run_single(self, prompt: list[dict[str, str]], n: int = 10) -> list[str]:
        assert isinstance(prompt, list)

        if n == 0:
            print("Max retries reached. Returning empty response.")
            return []
        
        if self.model_style == LMStyle.MidmAPIChat:
            try:
                response = await MidmRunner.client.chat.completions.create(
                        model=self.args.model,
                        messages=prompt,
                        **self.client_kwargs,
                    )
                if response.usage:        
                    self.usage_data[prompt[0]["content"]] = response.usage.dict()
                
            except (    
                openai.APIError,
                openai.RateLimitError,
                openai.InternalServerError,
                openai.OpenAIError,
                openai.APIStatusError,
                openai.APITimeoutError,
                openai.InternalServerError,
                openai.APIConnectionError,
            ) as e:
                print("Exception: ", repr(e))
                print("Sleeping for 30 seconds...")
                print("Consider reducing the number of parallel processes.")
                await asyncio.sleep(30)
                return await self._run_single(prompt, n=n - 1)
            except Exception as e:
                print(f"Failed to run the model for {prompt}!")
                print("Exception: ", repr(e))
                raise e

            return [c.message.content for c in response.choices]


        elif self.model_style == LMStyle.MidmAPIReason:
            try:    
                results = []
                for _ in range(self.args.repeat):
                    response = await MidmRunner.client.responses.create(
                        model=self.args.model,
                        input=prompt,
                        **self.client_kwargs,
                    )
                    results.append(response)
                if response.usage:        
                    self.usage_data[prompt[0]["content"]] = response.usage.dict()
            
            except (    
                openai.APIError,
                openai.RateLimitError,
                openai.InternalServerError,
                openai.OpenAIError,
                openai.APIStatusError,
                openai.APITimeoutError,
                openai.InternalServerError,
                openai.APIConnectionError,
            ) as e:
                print("Exception: ", repr(e))
                print("Sleeping for 30 seconds...")
                print("Consider reducing the number of parallel processes.")
                await asyncio.sleep(30)
                return await self._run_single(prompt, n=n - 1)
            except Exception as e:
                print(f"Failed to run the model for {prompt}!")
                print("Exception: ", repr(e))
                raise e
            
            # print(len([c.content[0].text for res in results for c in res.output]))
            return [c.content[0].text for res in results for c in res.output if c.type == 'message']
            
        