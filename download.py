import os
import shutil

# 1. (핵심) 'datasets' 라이브러리보다 먼저 HF_HOME을 설정합니다.
cache_dir = os.path.join(os.getcwd(), "hf_home")
os.environ["HF_HOME"] = cache_dir
print(f"Hugging Face 캐시 경로(HF_HOME) 설정: {cache_dir}")

# 2. (핵심) 환경 변수를 설정한 후에 라이브러리를 임포트합니다.
from datasets import load_dataset

# ... (이하 로직은 동일) ...
# (기존 캐시 삭제 로직)
# ...

try:
    load_dataset(
        "livecodebench/code_generation_lite",
        split="test",
        version_tag="release_v5",
        trust_remote_code=True,
        download_mode="force_redownload" # 삭제 후 재다운로드를 위해
    )
    print("캐시 다운로드 완료.")
except Exception as e:
    print(f"데이터셋 다운로드 중 에러 발생: {e}")