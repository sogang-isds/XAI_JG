import json
import linecache
import logging
import sys
from flask import jsonify

from error_code import ErrorElement


def allowed_file(filename, allowed_extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def json_response(data=None, msg="Success", code="E000"):
    return jsonify(msg=msg, data=data, code=code)


def json_response_element(error_element: ErrorElement):
    return json_response(msg=error_element.msg, code=error_element.code)


def print_exception(use_logger=False, exit=False):
    exc_type, exc_obj, tb = sys.exc_info()
    f = tb.tb_frame
    lineno = tb.tb_lineno
    filename = f.f_code.co_filename
    linecache.checkcache(filename)
    line = linecache.getline(filename, lineno, f.f_globals)
    line = line.strip()

    msg = "EXCEPTION IN ({}, LINE: {}, CODE: {}): {} {}".format(
        filename, lineno, line, exc_type, exc_obj
    )

    if use_logger:
        logging.error(msg)
    else:
        print(msg)

    if exit:
        sys.exit(1)

    return msg


def load_json(data_file, encoding="utf-8"):
    with open(data_file, "r", encoding=encoding) as f:
        data = json.load(f)

    return data


def save_to_json(data, filename="data.json", encoding="utf-8"):
    if filename[-4:] != "json":
        filename += ".json"

    with open(f"{filename}", "w", encoding=encoding) as fw:
        json.dump(data, fw, indent=4, ensure_ascii=False)


def read_file(file, encoding="utf-8"):
    lines = []
    with open(file, "r", encoding=encoding) as f:
        for line in f:
            lines.append(line.strip())

    return lines


def convert_to_bool(value):
    # 문자열을 소문자로 변환하여 비교
    str_value = str(value).strip().lower()

    # 참으로 변환할 수 있는 값들
    true_values = {"true", "1", "yes", "y", "on"}
    # 거짓으로 변환할 수 있는 값들
    false_values = {"false", "0", "no", "n", "off"}

    if str_value in true_values:
        return True
    elif str_value in false_values:
        return False
    else:
        raise ValueError(f"'{value}'는 bool로 변환할 수 없습니다.")
