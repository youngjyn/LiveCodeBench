import os
import json
from datetime import datetime
import numpy as np
from collections import defaultdict

from lcb_runner.runner.parser import get_args
from lcb_runner.utils.scenarios import Scenario
from lcb_runner.lm_styles import LanguageModelStore, LanguageModel, LMStyle
from lcb_runner.runner.runner_utils import build_runner
from lcb_runner.utils.path_utils import get_output_path, get_export_path
from lcb_runner.evaluation import extract_instance_results
from lcb_runner.prompts import format_prompt_generation, PromptConstants

from lcb_runner.runner.scenario_router import (
    build_prompt_benchmark,
    combine_results,
    sort_and_extract_save_results,
    get_metrics,
)
import asyncio
import random
import torch



def main():
    args = get_args()
       
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed) 
    

    print(f"LiveCodeBench Evaluation '{args.model}'")
    
    os.environ["MODEL_ENDPOINT"] = args.model_endpoint
    
    serving_platform = args.model_api_type.split('_')[0]
    api_type = args.model_api_type.split('_')[1]

    if args.model_endpoint == "https://api.openai.com/v1":
        if api_type == "chat":
            lmstyle = LMStyle.OpenAIChat
        elif api_type == "responses":
            lmstyle = LMStyle.OpenAIReason
    else:
        if api_type == "chat":
            lmstyle = LMStyle.MidmAPIChat
        elif api_type == "responses":
            lmstyle = LMStyle.MidmAPIReason
            
                
    model = LanguageModel(
        model_name=args.model,
        model_repr=args.model,  
        model_style=lmstyle,
        release_date=datetime.now(),
        link=None
    )
        
    benchmark, format_prompt = build_prompt_benchmark(args)
    if args.debug:
        print(f"Running with {len(benchmark)} instances in debug mode")
        benchmark = benchmark[:15]

    output_path = get_output_path(model.model_repr, args)
    # output_path = get_export_path(args.export_path)
    eval_file = output_path.replace(".json", "_eval.json")
    eval_all_file = output_path.replace(".json", "_eval_all.json")

    if args.continue_existing or args.continue_existing_with_eval:
        if os.path.exists(output_path):
            with open(output_path, "r") as f:
                old_save_results = json.load(f)
        elif os.path.exists(eval_all_file):
            with open(eval_all_file, "r") as f:
                old_save_results = json.load(f)
        else:
            print(
                f"File {output_path} does not exist in --continue_existing, starting from scratch"
            )
            old_save_results = []

        old_save_results = [
            instance
            for instance in old_save_results
            if instance["output_list"] and [x for x in instance["output_list"] if x]
        ]
        old_save_results_question_ids = [
            instance["question_id"] for instance in old_save_results
        ]
        remaining_benchmark = [
            instance
            for instance in benchmark
            if instance.question_id not in old_save_results_question_ids
        ]
        print(
            f"Found {len(old_save_results)} existing generations, continuing with {len(remaining_benchmark)} remaining"
        )
    else:
        old_save_results = []
        remaining_benchmark = benchmark

    if len(remaining_benchmark) > 0:
        runner = build_runner(args, model)
        # results: list[list[str]] = runner.run_main(remaining_benchmark, format_prompt)
        results = asyncio.run(runner.run_main(benchmark, format_prompt))
    else:
        results = []

    combined_results = combine_results(
        args.scenario, results, model, args.cot_code_execution
    )

    save_results = [
        instance.insert_output(outputs_list, extracted_list)
        for instance, (outputs_list, extracted_list) in zip(
            remaining_benchmark, combined_results
        )
    ]

    if args.continue_existing or args.continue_existing_with_eval:
        save_results += old_save_results

    save_results, combined_results = sort_and_extract_save_results(
        args.scenario, save_results
    )

    # with open(output_path, "w") as f:
    #     json.dump(save_results, f, indent=4)

    # for i in range(len(combined_results)):
    #     for j in range(len(combined_results[i][1])):
    #         if "def solve()" in combined_results[i][1][j]:
    #             from lcb_runner.utils.extraction_utils import extract_code, LMStyle

    #             combined_results[i][1][j] = extract_code(
    #                 combined_results[i][0][j], LMStyle.Gemini
    #             )
    #             if "\nsolve()" not in combined_results[i][1][j]:
    #                 combined_results[i][1][j] += "\n\nsolve()"

    #                 # combined_results[i][1][j] += "\n\nsolve()"
    #                 print(combined_results[i][1][j])

    if args.evaluate:
        if args.continue_existing_with_eval and os.path.exists(eval_all_file):
            with open(eval_all_file) as fp:
                old_eval_all_results = json.load(fp)

            if os.path.exists(eval_file):
                with open(eval_file) as fp:
                    old_eval_results = json.load(fp)
            else:
                old_eval_results = None

            old_eval_results_question_ids = [
                instance["question_id"] for instance in old_eval_all_results
            ]
            remaining_indices = [
                idx
                for idx in range(len(benchmark))
                if benchmark[idx].question_id not in old_eval_results_question_ids
            ]
            benchmark = [benchmark[idx] for idx in remaining_indices]
            combined_results = [combined_results[idx] for idx in remaining_indices]

            old_eval_size = len(old_eval_results_question_ids)
            new_eval_size = len(benchmark)

            if new_eval_size == 0:
                return

            print(f"Found {old_eval_size}, running evals for {new_eval_size} problems")

            metrics = get_metrics(args.scenario, args, benchmark, combined_results)
            graded = extract_instance_results(metrics[1])

            if old_eval_results:
                for key in metrics[0]:
                    if key in old_eval_results[0]:
                        if key != "detail":
                            metrics[0][key] = (
                                old_eval_size * old_eval_results[0][key]
                                + new_eval_size * metrics[0][key]
                            )
                            metrics[0][key] /= old_eval_size + new_eval_size

                for key in metrics[0]["detail"]:
                    if key in old_eval_results[0]["detail"]:
                        metrics[0]["detail"][key] = {
                            **metrics[0]["detail"][key],
                            **old_eval_results[0]["detail"][key],
                        }
                metrics[1] = {**metrics[1], **old_eval_results[1]}
            else:
                print("Old eval file not present, cannot update eval file")
                metrics = {}

        else:
            metrics = get_metrics(args.scenario, args, benchmark, combined_results)
            graded = extract_instance_results(metrics[1])
            old_eval_all_results = []
            old_eval_results = []

        if args.scenario == Scenario.codegeneration:
            if metrics:
                metadatas = metrics[2]
            else:
                metadatas = [[] for _ in benchmark]
            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list, extracted_list, graded_list, metadata=meta
                )
                for instance, (outputs_list, extracted_list), graded_list, meta in zip(
                    benchmark, combined_results, graded, metadatas
                )
            ]
            if metrics and old_eval_results:
                old_eval_results
                metrics[2] = old_eval_results[2] + metrics[2]
        elif args.scenario == Scenario.selfrepair:
            metadatas = metrics[2]
            with open(
                f"output/{model.model_repr}/{Scenario.codegeneration}_{args.codegen_n}_{args.temperature}_eval_all.json"
            ) as f:
                code_gen_evals = json.load(f)
            original_code_lists = [
                code_gen_eval["code_list"] for code_gen_eval in code_gen_evals
            ]

            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list,
                    extracted_list,
                    graded_list,
                    metadata=meta,
                    original_code_list=original_code_list,
                )
                for instance, (
                    outputs_list,
                    extracted_list,
                ), graded_list, meta, original_code_list in zip(
                    benchmark, combined_results, graded, metadatas, original_code_lists
                )
            ]

        else:
            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list, extracted_list, graded_list
                )
                for instance, (outputs_list, extracted_list), graded_list in zip(
                    benchmark, combined_results, graded
                )
            ]

        save_eval_results = old_eval_all_results + save_eval_results
        
        aaii(args, runner, metrics, save_eval_results)
                    
        with open(eval_file, "w") as f:
            json.dump(metrics, f, indent=4)

        with open(eval_all_file, "w") as f:
            json.dump(save_eval_results, f, indent=4)
            


def question_template_answer(result):
    prompt = f"### Question:\n{result['question_content']}\n\n"
    if result['starter_code']:
        prompt += (
            f"### Format: {PromptConstants.FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        )
        prompt += f"```python\n{result['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {PromptConstants.FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += f"### Answer: (use the provided format with backticks)\n\n"
    return prompt


def aaii(args, runner, metrics, save_eval_results):
    total_json = []
    repeats = defaultdict(list)

    for idx, result in enumerate(save_eval_results):
        for ridx in range(len(result['graded_list'])):
            sample = {}
            model_input = question_template_answer(result)
            
            usage = runner.usage_data[model_input]
            if usage:
                status = True
                if args.model_api_type=='vllm_chat':
                    input_tokens = usage['prompt_tokens']
                    output_tokens = usage['completion_tokens']                    
                elif args.model_api_type=='vllm_responses':
                    input_tokens = usage['input_tokens']
                    output_tokens = usage['output_tokens']
                
            
            model_output = result['output_list'][ridx]
            processed_output = result['code_list'][ridx]
            pass_at_1 = 1.0 if result['graded_list'][ridx] else 0.0
            score = [
                {
                "metric": "pass@1",
                "value": pass_at_1
                }
            ]
            repeats[ridx].append(pass_at_1)
            
            sample['model_inputs'] = [model_input]
            sample['model_outputs'] = [model_output]
            sample['processed_model_outputs'] = [processed_output]
            sample['score'] = score
            sample['n-tokens-inputs'] = [input_tokens]
            sample['n-tokens-outputs'] = [output_tokens]
            sample['status'] = True if status else False
            
            total_json.append(sample)


    score_json = [
        {
        "task_name":"LiveCodeBench",
        "score":
            [
                {
                    "metric": "pass@1",
                    "value": metrics[0]['pass@1']
                }
            ],
            "n-samples": len(metrics[1]) * args.repeat
        }
    ]

    # repeat_scores = defaultdict(list)
    for i in range(len(repeats)):
        score_json.append(
            {
                "subtask_name": f"Repeat{i+1}",
                "score": [
                {
                    "metric": "pass@1",
                    "value": sum(repeats[i])/len(repeats[i])
                }
                ],
                "n-samples": len(metrics[1])
            },
        )
  

    argument = vars(args)
    if "scenario" in argument and isinstance(argument["scenario"], Scenario):
        argument["scenario"] = argument["scenario"].value
    
    os.makedirs(f"{args.export_path}", exist_ok=True)
    with open(f"{args.export_path}/configuration.json", "w") as f:
        json.dump(argument, f, indent=4)
    
    with open(f"{args.export_path}/score.json", "w") as f:
        json.dump(score_json, f, indent=4)

    with open(f"{args.export_path}/samples.jsonl", "w") as f:
        for item in total_json:
            json_string = json.dumps(item, ensure_ascii=False)
            f.write(json_string + '\n')
            
        
                    
if __name__ == "__main__":
    main()
