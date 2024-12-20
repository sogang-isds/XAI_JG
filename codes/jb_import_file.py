import os
import re
import openai
import numpy as np
import json
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from docx import Document
from common import APP_ROOT

def extract_text_from_docx(docx_path):
    """
    입력된 워드 파일을 txt 파일 형식으로 변환

    input:
        file_content: 워드 파일

    output:
        clauses: 정관 텍스트 파일
    """

    document = Document(docx_path)

    extracted_text = ""
    for paragraph in document.paragraphs:
        extracted_text += paragraph.text + "\n"

    return extracted_text

def txt_to_json(file_content):
    """
    입력된 정관 텍스트 파일을 json 형식으로 변환

    input:
        file_content: 정관 텍스트 파일

    output:
        clauses: json 형식의 정관
    """
    lines = file_content.split("\n")
    clauses = {}
    index = -1

    for line in lines:
        if line.startswith("제") and "조" in line:
            index += 1
            clauses[str(index)] = line.strip()
        elif line.strip() and index >= 0:
            clauses[str(index)] += " " + line.strip()

    return clauses


def remove_first_match(text, pattern):
    """
    전처리 - 텍스트에서 패턴과 첫 번째 매칭되는 부분을 제거

    input:
        text: 전처리할 텍스트
        pattern: 제거할 패턴

    output:
        text: 전처리된 텍스트
    """
    # 패턴을 컴파일
    regex = re.compile(pattern)
    # 첫 번째 매칭 찾기
    match = regex.search(text)
    # 매칭된 부분이 있으면 제거
    if match:
        start, end = match.span()
        text = text[:start] + text[end:]

    return text


def split_json_objects(json_string):
    """
    txt 형태로 저장된 json 파일을 json object 단위로 분리

    input:
        json_string: txt 형태로 저장된 json 파일

    output:
        objects: 분리된 json object 리스트
    """
    objects = []
    balance = 0
    start = 0

    for i, char in enumerate(json_string):
        if char == "{":
            if balance == 0:
                start = i
            balance += 1
        elif char == "}":
            balance -= 1
            if balance == 0:
                objects.append(json_string[start : i + 1])

    return objects


def to_vector_list(json_objects):
    """
    json object 리스트에서 벡터 리스트 추출

    input:
        json_objects: json object 리스트

    output:
        result: 벡터 리스트 (여기서는 보통 임베딩 벡터를 활용한다.)
    """
    result = []
    for obj in json_objects:
        tmp = json.loads(obj)
        result.append(tmp["embedding"])

    return np.array(result)


def open_vector(file_path):
    """
    입력받은 파일을 읽어서 벡터 리스트로 변환

    input:
        file_path: 벡터 파일 경로(확장자 무관한지 확인필요)

    output:
        file_list: 벡터 리스트
    """
    try:
        with open(file_path, "r") as fd:
            file = fd.read()
    except FileNotFoundError:
        raise FileNotFoundError(
            "There is no embedding vector file. Check the file path."
        )

    file = split_json_objects(file)
    file_list = to_vector_list(file)
    return file_list


def getting_bm25_with_cosine_sim(corpus, query_list, paragraph_vectors, doc_vectors):
    """
    query_list와 paragraph_vectors를 이용하여 BM25와 Cosine Similarity를 이용하여 문서를 추출하는 함수

    input:
        corpus: list, 표준 정관 + 리라이트 정관
        query_list: list, 입력 회사 정관
        paragraph_vectors: np.array, 입력 회사 정관 벡터 리스트
        doc_vectors: np.array, 표준 정관 + 리라이트 정관 벡터 리스트

    output:
        idx_list: list, 추출된 문서 인덱스 리스트
    """
    # 오류 검증
    if len(corpus) != len(doc_vectors):
        raise ValueError(
            f"Length of corpus and doc_vectors should be same.\nCorpus: {len(corpus)}, Doc_vectors: {len(doc_vectors)}"
        )
    if len(query_list) != len(paragraph_vectors):
        raise ValueError(
            f"Length of query_list and paragraph_vectors should be same.\nQuery_list: {len(query_list)}, Paragraph_vectors: {len(paragraph_vectors)}"
        )

    # 토크나이저
    tokenizer = AutoTokenizer.from_pretrained("beomi/llama-2-ko-7b")
    tokenized_corpus = [tokenizer.tokenize(doc) for doc in corpus]

    # BM25 모델 생성
    bm25 = BM25Okapi(tokenized_corpus)

    # 쿼리
    tokenized_query = [tokenizer.tokenize(doc) for doc in query_list]

    # 각 문서에 대한 BM25 점수 계산
    doc_scores = [bm25.get_scores(query) for query in tokenized_query]

    # Normalization
    scaler = MinMaxScaler()
    normalized_doc_scores = [
        scaler.fit_transform(np.array(scores).reshape(-1, 1)).flatten()
        for scores in doc_scores
    ]

    bm25_weight = 0.2
    embedding_weight = 0.8

    idx_list = []

    for idx, i in enumerate(paragraph_vectors):
        vec = i.reshape(1, -1)
        cosine_sim = cosine_similarity(vec, doc_vectors)[0]
        # print(idx)
        bm25_score = normalized_doc_scores[idx]
        combined_score = bm25_weight * bm25_score + embedding_weight * cosine_sim
        sorted_indices = np.argsort(combined_score)[::-1]
        idx_list.append(sorted_indices[:5])

    return idx_list


def generate_gpt(model, input_text):
    """
    어떤 prompt가 들어오든, GPT 모델을 활용하여 답변을 생성하는 함수

    input:
        model: GPT 모델(gpt-4o, gpt-4o-mini 등)
        input_text: 사용자 입력 문장

    output:
        res: 생성된 답변
    """
    messages = [
        {"role": "system", "content": "You are a professional Lawyer"},
        {"role": "user", "content": input_text},
    ]
    response = openai.chat.completions.create(
        model=model, messages=messages, temperature=0.5
    )
    res = response.choices[0].message.content
    return res


def get_sb_numbers(category, jg_dict):
    """
    기재사항에 정의된 카테고리-상법조항 결과에서 상법조항을 반환하는 함수
    """
    categories = category.split("#")

    values = []

    for cat in categories:
        for key, value in jg_dict["절대적 기재사항"].items():
            if cat in key:
                values += value.split(",")
        for key, value in jg_dict["상대적 기재사항"].items():
            if cat in value:
                values += value[cat].split(",")
        for key, value in jg_dict["임의적 기재사항"].items():
            if cat in key:
                values += value.split(",")

    values = ",".join(list(set(values)))
    if len(values) == 0:
        return "관련 조항 없음"
    else:
        return values


def get_sb_numbers_base(category, jg_dict):
    """
    기재사항에 정의된 카테고리-상법조항 결과에서 상법조항을 반환하는 함수
    """
    categories = category.split("#")

    for cat in categories:
        for key, value in jg_dict["절대적 기재사항"].items():
            if cat in key:
                return value
        for key, value in jg_dict["상대적 기재사항"].items():
            if cat in value:
                return value[cat]
        for key, value in jg_dict["임의적 기재사항"].items():
            if cat in key:
                return value
    return "관련 조항 없음"


def replace_jg_value(jg_value, ref_dict):
    keys = jg_value.split(",")
    replaced_values = [ref_dict.get(key.strip(), key) for key in keys]
    return "\n\n".join(replaced_values)


## 상법 조항을 참조하는 상법 시행령을 반환하는 함수

with open(os.path.join(APP_ROOT, "data/matched_laws.json"), "r") as f:
    sb_law_dict = json.load(f)


def extract_clause_number(text):
    matches = re.findall(r"제\d+조의?\d*", text)
    return matches if matches else None


def map_law_to_sb_dict(law_clauses):
    if not law_clauses:  
        return []
    matching_keys = []
    for law_clause in law_clauses:
        for key, value in sb_law_dict.items():
            if law_clause in value.split(", "):  
                matching_keys.append(key)
    return matching_keys


def find_law_content(law_articles, data):
    if not law_articles:
        return "\n"
    content_list = []
    for law_article in law_articles:
        for item in data:
            if item.startswith(law_article):
                content_list.append(item)
    return "\n\n".join(content_list) if content_list else "\n"


def extract_article_numbers(text):
    """
    입력값이 문자열인지 확인하고, 아니면 빈 문자열 반환
    """
    try:
        results = re.findall(r"제\s*\d+\s*조(?:의\d*)?", text)
    except TypeError:
        return ""

    try:
        return results[0].strip()
    except IndexError:
        return ""


def find_matching_index(df, title):
    """
    데이터프레임에서 특정 제목과 일치하는 행의 인덱스를 찾는 함수
    """
    for idx, row in df.iterrows():
        input_title = extract_article_numbers(row["입력 정관"])
        input_title = input_title.strip()

        if input_title == title:
            return idx

    return None
