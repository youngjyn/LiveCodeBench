#!/bin/bash

set -e

python -m lcb_runner.runner.main \
      --model pro4test \
      --model-endpoint http://localhost:8000/v1 \
      --scenario codegeneration \
      --evaluate \
      --release_version release_v5 \
      --start_date 2024-07-01 \
      --end_date 2024-12-31 \
      --repeat 3 \
      --model-api-type vllm_chat \
      --model-num-workers 32 \
      --model-retries 30 \
      --model-timeout 600 \
      --model-gen-kwargs '{"temperature":0.6,"top_p":1.0, "max_tokens":16384, "min_tokens": 0, "chat_template_kwargs": {"reasoning": "on"},"presence_penalty": 0.0,"frequency_penalty": 0.0,"repetition_penalty": 1.0,"top_k": 0,"min_p": 0.0}' \
      --seed 1234
