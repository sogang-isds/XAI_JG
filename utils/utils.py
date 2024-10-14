import json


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
