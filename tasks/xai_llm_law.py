import os
import time

from celery.utils.log import get_task_logger
from openai import RateLimitError

from codes.legal_advisor import LegalAdvisor
from utils.splitter import find_title_idx_in_document
from utils.utils import load_json, save_to_json

logger = get_task_logger(__name__)

import requests
from celery import Celery

from config import (
    MQ_CELERY_BROKER_URL,
    MQ_CELERY_BACKEND_URL,
    CELERY_TASK_NAME,
    GPT_MODEL,
    DEBUG,
    LANGSMITH_API_KEY,
    OPENAI_API_KEY,
    LANGCHAIN_PROJECT,
    APP_ROOT,
)

if DEBUG:
    logger.setLevel("DEBUG")

app = Celery(
    CELERY_TASK_NAME, broker=MQ_CELERY_BROKER_URL, backend=MQ_CELERY_BACKEND_URL
)

# Set Langsmith environment variables
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY  # Update to your API key

# Set OpenAI environment variables
openai_api_key = os.environ.get("OPENAI_API_KEY")

if not openai_api_key:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

VERIFY_SSL = False if DEBUG else True

RETRY_COUNT = 5
RETRY_WAIT = 10


@app.task(bind=True)
def generate_advice_all(
    self,
    uid,
    file_path,
    callback_url,
    paragraphs_idxs,
    is_public_company=True,
    gpt_model=GPT_MODEL,
):
    # shorten the task_id
    task_id = self.request.id
    task_id = task_id[:8]

    cache_dir = os.path.join(APP_ROOT, "tmp", uid)
    advisor = LegalAdvisor(
        file_path,
        is_public_company=is_public_company,
        cache_dir=cache_dir,
        gpt_model=gpt_model,
    )

    # 절대적 기재사항 분석
    absolute_result = advisor.get_absolute_result()

    data = {
        "uid": uid,
        "abs_result": absolute_result,
    }

    # 파일 저장
    save_to_json(data, os.path.join(cache_dir, "abs_result.json"))

    auth_token = ""

    try:
        response = requests.post(
            callback_url,
            headers={"Authorization": auth_token},
            json=data,
            verify=VERIFY_SSL,
        )
    except requests.exceptions.ConnectionError as e:
        logger.error(f"({task_id}) ConnectionError: {e}, {callback_url}")
        return False

    # 200 OK
    if response.status_code not in [200, 201]:
        logger.error(
            f"({task_id}) HTTP Error: {response.status_code} - {response.text}"
        )
        return False

    # 상대적 기재사항 분석
    relative_result = advisor.get_relative_result()

    for idxs, result in zip(paragraphs_idxs, relative_result):
        result["document_idx"] = idxs

    data = {"uid": uid, "rel_result": relative_result}

    # 파일 저장
    save_to_json(data, os.path.join(cache_dir, "rel_result.json"))

    auth_token = ""

    try:
        response = requests.post(
            callback_url,
            headers={"Authorization": auth_token},
            json=data,
            verify=VERIFY_SSL,
        )
    except requests.exceptions.ConnectionError as e:
        logger.error(f"({task_id}) ConnectionError: {e}, {callback_url}")
        return False

    # 200 OK
    if response.status_code not in [200, 201]:
        logger.error(
            f"({task_id}) HTTP Error: {response.status_code} - {response.text}"
        )
        return False

    return data


if __name__ == "__main__":
    # set worker options
    worker_options = {
        "loglevel": "INFO",
        "traceback": True,
        "concurrency": 25,
    }

    # set queue
    app.conf.task_default_queue = CELERY_TASK_NAME

    worker = app.Worker(**worker_options)

    # start worker
    worker.start()
