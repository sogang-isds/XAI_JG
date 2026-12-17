import pickle
import shutil

from celery import Celery, signature
import requests

from error_code import ErrorCode, ErrorElement
from logger import logger
import os
import ssl
import string
import time
from datetime import datetime
import random
from urllib.parse import urljoin

import pandas as pd

# from celery import Celery, signature
from flask import Flask, request, jsonify, json, render_template, Blueprint
from flask_cors import CORS
from werkzeug.utils import secure_filename

# from error_code import ErrorCode, ErrorElement
# from inference_reference import RetrievalSearch

from config import (
    CELERY_TASK_NAME,
    DEFAULT_CALLBACK_URL,
    GPT_MODEL,
    MQ_CELERY_BROKER_URL,
    SERVER_PORT,
    APP_ROOT,
    SERVICE_URL,
    UPLOAD_FOLDER,
    OPENAI_API_KEY,
    SSL_CERT,
    SSL_KEY,
    DEBUG,
    URL_PREFIX,
)

from utils.splitter import JeongguanSplitterText
from utils.utils import (
    allowed_file,
    convert_to_bool,
    json_response_element,
    json_response,
    read_file,
    load_json,
    save_to_json,
)

VERIFY_SSL = False if DEBUG else True

logger.info("Start XAI_Law Web Server!")

app = Flask(__name__)
app.config["SECRET_KEY"] = "secret!"
app.config["UPLOAD_FOLDER"] = os.path.join(APP_ROOT, UPLOAD_FOLDER)
app.config["JSON_AS_ASCII"] = False  # 한국어 지원을 위한 설정
app.config["JSONIFY_MIMETYPE"] = "application/json; charset=utf-8"
app.json.sort_keys = True

CORS(app, resources={f"/{URL_PREFIX}/*": {"origins": "*"}})

ALLOWED_EXTENSIONS = {"txt"}
xai = Blueprint("xai", __name__, url_prefix=f"/{URL_PREFIX}")

task = Celery("tasks", broker=MQ_CELERY_BROKER_URL)


def save_file_from_request(request, field="file", folder="temp"):
    # check if the post request has the file part
    if type(field) == str:
        field = [field]
    elif type(field) == list:
        pass
    else:
        raise ValueError("field must be str or list")

    for f in field:
        if f not in request.files:
            return ErrorCode.NO_FILE_PART

    files = [request.files[f] for f in field]

    output_dict = dict()

    for f, file in zip(field, files):
        # if user does not select file, browser also
        # submit an empty part without filename
        if file.filename == "":
            return ErrorCode.NO_SELECTED_FILE

        if file and allowed_file(file.filename, ALLOWED_EXTENSIONS):
            filename = secure_filename(file.filename)
            file_name, file_ext = os.path.splitext(filename)

            #
            # 파일을 웹에서 접근 가능한 경로에 저장(ASR Worker에서 받아가는 경로)
            #
            date_str = datetime.now().strftime("%Y%m%d")
            letters = string.ascii_lowercase
            rand_str = "".join(random.choice(letters) for i in range(5))

            file_dir = os.path.join(app.config["UPLOAD_FOLDER"], folder, date_str)
            new_file = f"{file_name}_{rand_str}{file_ext}"
            file_url = urljoin(
                SERVICE_URL, os.path.join(UPLOAD_FOLDER, folder, date_str, new_file)
            )  # 다운로드 가능한 URL

            os.makedirs(file_dir, exist_ok=True)
            file_path = os.path.join(file_dir, new_file)
            file.save(file_path)

            output_dict[f] = (file_path, file_url)
        else:
            return ErrorCode.NOT_ALLOWED_FILE_EXTENSION

    if len(output_dict) == 0:
        return ErrorCode.NO_SELECTED_FILE
    else:
        return output_dict


@xai.route("/")
def index():
    return render_template("index.html", debug=DEBUG)


@xai.route("/analyze", methods=["POST"])
def analyze():
    # get flask post data
    mode = request.form.get("mode")
    callback_url = request.form.get("callback_url")

    input_uid = request.form.get("uid")
    gpt_model = request.form.get("gpt_model", GPT_MODEL)
    is_public_company = request.form.get("is_public_company", False)
    is_public_company = convert_to_bool(is_public_company)

    if mode == "test":
        file_path = "data/raw_text/1.txt"
    else:
        results = save_file_from_request(request, folder="jeongguan")
        if type(results) == ErrorElement:
            return json_response_element(results)
        else:
            file_path, file_url = results["file"]

    if callback_url is None:
        callback_url = DEFAULT_CALLBACK_URL

    outputs = dict()

    if input_uid:
        uid = input_uid
    else:
        # generate doc_id with date and random number
        uid = datetime.now().strftime("%Y%m%d%H%M%S") + str(random.randint(1000, 9999))

    # create empty dir for uid (for callback test)
    tmp_path = os.path.join("tmp", uid)
    os.makedirs(tmp_path, exist_ok=True)

    _, file_ext = os.path.splitext(file_path)

    # copy file to tmp dir
    dest_file = os.path.join(tmp_path, f"input_text{file_ext}")
    shutil.copy(file_path, dest_file)

    try:
        splitter = JeongguanSplitterText(file_path, verbose=True)
    except AssertionError:
        return json_response(
            msg=ErrorCode.INVALID_DOCUMENT.msg, code=ErrorCode.INVALID_DOCUMENT.code
        )

    document = splitter.get_document(sub_chapter=True)

    # 문단 임베딩
    paragraphs_list, paragraphs_idxs = splitter.get_paragraphs(include_title=True)

    advice_task_name = f"{CELERY_TASK_NAME}.generate_advice_all"

    # make list to key value pair
    paragraph_dict = {str(i): p for i, p in enumerate(paragraphs_list)}
    out_file = os.path.join(tmp_path, f"list_jo.json")
    save_to_json(paragraph_dict, out_file)

    # call celery task
    advice_task = signature(
        advice_task_name,
        args=(
            uid,
            out_file,
            callback_url,
            paragraphs_idxs,
            is_public_company,
            gpt_model,
        ),
        app=task,
        queue=CELERY_TASK_NAME,
    )
    advice_task.apply_async()

    outputs["uid"] = uid
    # outputs["checklist_questions"] = questions_dict

    if input_uid is None:
        outputs["document"] = document
        # outputs["doc_paragraphs"] = paragraphs_list

    # save outputs to json (for later test)
    outputs_path = os.path.join(tmp_path, "outputs.json")
    save_to_json(outputs, outputs_path)

    return json_response(
        msg=ErrorCode.SUCCESS.msg, code=ErrorCode.SUCCESS.code, data=outputs
    )


@xai.route("/callback_test", methods=["POST"])
def callback_test():
    callback_url = request.form.get("callback_url", DEFAULT_CALLBACK_URL)
    uid = request.form.get("uid")

    if not uid:
        return json_response(
            msg=ErrorCode.INVALID_PARAMETER.msg, code=ErrorCode.INVALID_PARAMETER.code
        )

    dest_dir = os.path.join("tmp", uid)
    abs_result_file = os.path.join(dest_dir, "abs_result.json")
    abs_result = load_json(abs_result_file)

    rel_result_file = os.path.join(dest_dir, "rel_result.json")
    rel_result = load_json(rel_result_file)

    def callback_post(data, callback_url):
        # call callback url
        auth_token = ""

        try:
            response = requests.post(
                callback_url,
                headers={"Authorization": auth_token},
                json=data,
                verify=VERIFY_SSL,
            )
        except requests.exceptions.ConnectionError as e:
            logger.error(f"(ConnectionError: {e}, {callback_url}")
            return False

        # 200 OK
        if response.status_code not in [200, 201]:
            logger.error(f"(HTTP Error: {response.status_code} - {response.text}")
            return False

        return True

    if not callback_post(abs_result, callback_url):
        return json_response(
            msg=ErrorCode.CALLBACK_ERROR.msg, code=ErrorCode.CALLBACK_ERROR.code
        )
    if not callback_post(rel_result, callback_url):
        return json_response(
            msg=ErrorCode.CALLBACK_ERROR.msg, code=ErrorCode.CALLBACK_ERROR.code
        )

    return json_response(msg=ErrorCode.SUCCESS.msg, code=ErrorCode.SUCCESS.code)


@xai.route("/callback_result", methods=["POST"])
def callback_result():
    # get json data
    data = request.get_json()

    uid = data.get("uid")

    print(f"uid: {uid}")
    # create idx dir
    dest_dir = os.path.join("tmp", uid)
    os.makedirs(dest_dir, exist_ok=True)

    if "abs_result" in data:
        save_to_json(data, os.path.join(dest_dir, "abs_result_callback.json"))
    elif "rel_result" in data:
        save_to_json(data, os.path.join(dest_dir, "rel_result_callback.json"))
    else:
        save_to_json(data, os.path.join(dest_dir, "result_callback.json"))

    return json_response(msg=ErrorCode.SUCCESS.msg, code=ErrorCode.SUCCESS.code)


@xai.route("/get_result", methods=["GET"])
def get_result():
    """
    UI에서 결과를 확인하기 위한 API (for demo)
    :return:
    """
    uid = request.args.get("uid")

    if not uid:
        return json_response(
            msg=ErrorCode.INVALID_PARAMETER.msg, code=ErrorCode.INVALID_PARAMETER.code
        )

    dest_dir = os.path.join("tmp", uid)
    result_file = os.path.join(dest_dir, "result.json")

    # 파일이 존재하지 않을 경우
    if not os.path.exists(result_file):
        return json_response(msg=ErrorCode.NO_RESULT.msg, code=ErrorCode.NO_RESULT.code)

    result = load_json(result_file)

    return json_response(
        msg=ErrorCode.SUCCESS.msg, code=ErrorCode.SUCCESS.code, data=result
    )


app.register_blueprint(xai)

if __name__ == "__main__":
    # Set OpenAI environment variables
    openai_api_key = os.environ.get("OPENAI_API_KEY")

    if not openai_api_key:
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    try:
        port = SERVER_PORT
    except ImportError:
        port = 5000

    upload_folder = os.path.join(APP_ROOT, UPLOAD_FOLDER)
    os.makedirs(upload_folder, exist_ok=True)

    ssl_context = None
    if SSL_CERT and SSL_KEY and os.path.exists(SSL_CERT) and os.path.exists(SSL_KEY):
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(certfile=SSL_CERT, keyfile=SSL_KEY)

    app.run(host="0.0.0.0", port=port, debug=DEBUG, ssl_context=ssl_context)
