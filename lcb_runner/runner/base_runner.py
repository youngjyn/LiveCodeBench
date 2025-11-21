import os
import json
from abc import ABC, abstractmethod

from tqdm import tqdm

from lcb_runner.lm_styles import LanguageModel
from lcb_runner.utils.path_utils import get_cache_path
# from lcb_runner.utils.multiprocess import run_tasks_in_parallel
from lcb_runner.runner.scenario_router import Scenario
import asyncio  # 1. asyncio 임포트
from tqdm.asyncio import tqdm as async_tqdm

class BaseRunner(ABC):
    def __init__(self, args, model: LanguageModel):
        self.args = args
        self.model = model
        self.client_kwargs: dict[str | str] = {}

        if self.args.use_cache:
            self.cache_path = get_cache_path(model.model_repr, args)
            if os.path.exists(self.cache_path):
                with open(self.cache_path) as f:
                    self.cache: dict = json.load(f)
            else:
                self.cache = {}
        else:
            self.cache_path = None
            self.cache = None

        if self.args.model_num_workers > 0:
            self.semaphore = asyncio.Semaphore(self.args.model_num_workers)
        else:
            self.semaphore = None # Semaphore 비활성화
        
    def save_cache(self):
        if self.args.use_cache:
            with open(self.cache_path, "w") as f:
                json.dump(self.cache, f, indent=4)

    # @abstractmethod
    async def _run_single(self, prompt: str | list[dict[str, str]]) -> list[str]:
        pass

    # @staticmethod
    # def run_single(combined_args) -> list[str]:
    #     """
    #     Run the model for a single prompt and return the output
    #     Static method to be used in multiprocessing
    #     Calls the _run_single method with the combined arguments
    #     """
    #     prompt: str | list[dict[str, str]]
    #     cache: dict[str, str]
    #     call_method: callable
    #     prompt, cache, args, call_method = combined_args

    #     if isinstance(prompt, list):
    #         prompt_cache = json.dumps(prompt)
    #     elif isinstance(prompt, tuple):
    #         prompt_cache = prompt[0] + json.dumps(prompt[1])
    #     else:
    #         prompt_cache = prompt      

    #     if cache is not None and prompt_cache in cache:
    #         if len(cache[prompt_cache]) == args.repeat:
    #             return cache[prompt_cache]

    #     result = call_method(prompt, args.model_retries)
    #     assert len(result) == args.repeat

    #     return result

    # def run_batch(self, prompts: list[str | list[dict[str, str]]]) -> list[list[str]]:
    #     outputs = []
    #     arguments = [
    #         (
    #             prompt,
    #             self.cache,  ## pass the cache as argument for cache check
    #             self.args,  ## pass the args as argument for cache check
    #             self._run_single,  ## pass the _run_single method as argument because of multiprocessing
    #         )
    #         for prompt in prompts
    #     ]
    #     if self.args.model_num_workers > 1:
    #         parallel_outputs = run_tasks_in_parallel(
    #             self.run_single,
    #             arguments,
    #             self.args.model_num_workers,
    #             use_progress_bar=True,
    #         )
    #         for output in parallel_outputs:
    #             if output.is_success():
    #                 outputs.append(output.result)
    #             else:
    #                 print("Failed to run the model for some prompts")
    #                 print(output.status)
    #                 print(output.exception_tb)
    #                 outputs.extend([""] * self.args.repeat)
    #     else:
    #         outputs = [self.run_single(argument) for argument in tqdm(arguments)]

    #     if self.args.use_cache:
    #         for prompt, output in zip(prompts, outputs):
    #             if isinstance(prompt, list):
    #                 prompt_cache = json.dumps(prompt)
    #             elif isinstance(prompt, tuple):
    #                 prompt_cache = prompt[0] + json.dumps(prompt[1])
    #             else:
    #                 prompt_cache = prompt
    #             self.cache[prompt_cache] = output  ## save the output to cache

    #     return outputs

    # 5. 'run_batch'를 'async def'로 변경하고 asyncio.gather 사용
    async def run_batch(self, prompts: list[str | list[dict[str, str]]]) -> list[list[str]]:
        
        # 5-1. 캐시 읽기 또는 async 호출을 처리하는 헬퍼 함수
        async def run_or_get_from_cache(prompt):
            # 캐시 키 생성 (기존 static run_single 로직)
            if isinstance(prompt, list):
                prompt_cache = json.dumps(prompt)
            elif isinstance(prompt, tuple):
                prompt_cache = prompt[0] + json.dumps(prompt[1])
            else:
                prompt_cache = prompt
            
            # 캐시 확인
            if self.cache is not None and prompt_cache in self.cache:
                if len(self.cache[prompt_cache]) == self.args.repeat:
                    return (prompt_cache, self.cache[prompt_cache]) # 캐시된 결과 반환

            # 캐시에 없으면 'await'로 _run_single 호출
            # (자식 클래스의 async _run_single이 호출됨)
            # result = await self._run_single(prompt, n=self.args.model_retries)
            if self.semaphore:
                async with self.semaphore:
                    # 세마포어(입장권)를 획득한 작업만 API를 호출
                    result = await self._run_single(prompt, n=self.args.model_retries)
            else:
                # Semaphore가 비활성화된 경우(0 이하) 무제한 호출
                result = await self._run_single(prompt, n=self.args.model_retries)
                
            assert len(result) == self.args.repeat
            return (prompt_cache, result)

        # 5-2. 모든 프롬프트에 대한 작업(task) 생성
        tasks = [run_or_get_from_cache(prompt) for prompt in prompts]
        
        # 5-3. (핵심) 'asyncio.gather'를 'async_tqdm.gather'로 변경
        results_with_exceptions = await async_tqdm.gather(
            *tasks, 
            desc="\\nRequesting API" # tqdm 설명 추가
        )
        
        # 5-4. 결과 처리 및 캐시 저장
        outputs = []
        for i, output in enumerate(results_with_exceptions):
            if isinstance(output, Exception):
                # 멀티프로세싱 코드와 동일하게 에러 처리
                print(f"Failed to run model for prompt: {prompts[i]}")
                # print(output) # 예외 출력
                outputs.append([""] * self.args.repeat) # 빈 결과 추가
            else:
                # 성공 시 결과 처리
                (prompt_cache, result) = output
                outputs.append(result)
                
                # 메인 프로세스에서 캐시 저장 (asyncio 레이스 컨디션 방지)
                if self.args.use_cache and prompt_cache not in self.cache:
                    self.cache[prompt_cache] = result
        
        return outputs

    async def prompts_to_outputs(
        self, prompts: list[str | list[dict[str, str]]]
    ) -> list[list[str]]:
        outputs = []
        if self.args.use_cache:
            batch_size = self.args.cache_batch_size
            # tqdm은 배치 단위(동기)로 돌므로 그대로 사용 가능
            for i in tqdm(range(0, len(prompts), batch_size), desc="\\nRequesting API"):
                batch = prompts[i : i + batch_size]
                # 6-1. 'await'로 async run_batch 호출
                batch_outputs = await self.run_batch(batch)
                outputs.extend(batch_outputs)
                self.save_cache()
        else:
            # 6-2. 'await'로 async run_batch 호출
            outputs = await self.run_batch(prompts)
        return outputs

    async def run_main_repair(self, benchmark: list, format_prompt: callable) -> list[list[str]]:
        assert self.args.reapeat == 1
        with open(
            f"output/{self.model.model_repr}/{Scenario.codegeneration}_{self.args.codegen_n}_{self.args.temperature}_eval_all.json"
        ) as f:
            check_metadata_list = json.load(f)

        outputs = [
            [None for _ in range(self.args.codegen_n)]
            for _ in range(len(benchmark))
        ]
        prompts = []
        prompt_index_to_question_idx = {}
        prompt_index_to_code_idx = {}
        count = 0

        for problem_idx, problem in enumerate(benchmark):
            for check_metadata_idx, check_metadata in enumerate(check_metadata_list):
                if problem.question_id == check_metadata['question_id']:
                    count += 1 
                    question_content = check_metadata["question_content"]
                    code_list = check_metadata["code_list"]
                    output_list = check_metadata["output_list"]
                    graded_list = check_metadata["graded_list"]
                    metadata = check_metadata["metadata"]
                    for code_idx in range(len(code_list)):
                        prompt = format_prompt(
                            question_content,
                            self.model.model_style,
                            code_list[code_idx],
                            graded_list[code_idx],
                            metadata[code_idx],
                        )
                        if prompt == "":
                            outputs[problem_idx][code_idx] = output_list[code_idx]
                            continue
                        prompts.append(prompt)
                        prompt_index_to_question_idx[len(prompts) - 1] = problem_idx
                        prompt_index_to_code_idx[len(prompts) - 1] = code_idx

        assert len(benchmark)==count, f"{len(benchmark)=}!={count=}"

        prompt_outputs = await self.prompts_to_outputs(prompts)
        for prompt_idx, output in enumerate(prompt_outputs):
            question_idx = prompt_index_to_question_idx[prompt_idx]
            code_idx = prompt_index_to_code_idx[prompt_idx]
            outputs[question_idx][code_idx] = output

        return outputs

    async def run_main(self, benchmark: list, format_prompt: callable) -> list[list[str]]:
        if self.args.scenario == Scenario.selfrepair:
            return await self.run_main_repair(benchmark, format_prompt)

        prompts = [
            format_prompt(problem, self.model.model_style) for problem in benchmark
        ]
        outputs = await self.prompts_to_outputs(prompts)
        return outputs
