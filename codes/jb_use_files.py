import os
import json
import pandas as pd


def load_data(current_id):
    '''
    회사에 따라 새로운 파일을 업로드 하는 경우, 해당 파일 및 공통 사용 파일을 불러오는 함수

    input:
        current_id: str, 회사 id

    output:
        input_jg: dict, 정관 데이터
        jg_sb_dict: dict, 상법 데이터
        ref_sb: dict, 상법 본문
        idx_sb_dict: dict, 상법 이름 - 인덱스 태깅
        standard_jg_list: dict, 정관 데이터
        jg_category: dict, 카테고리 태깅
        rewritting_query: pd.DataFrame, 카테고리 태깅
    '''
    with open(f"./data/company/{current_id}_list_jo.json", "r") as f:
        input_jg = json.load(f)
    with open("./data/기재사항_final.json", "r") as f:
        jg_sb_dict = json.load(f)
    with open("./data/sangbub_jo_prompt.json", "r") as f:
        ref_sb = json.load(f)
    with open("./data/sb_name_index.json", "r") as f:
        idx_sb_dict = json.load(f)
    with open("./data/standard_large_list_jo.json", "r") as f:
        standard_jg_list = json.load(f)
    with open("./data/category_rewriting_include_sb_rel_gpt_0715_copy.json", "r") as f:
        jg_category = json.load(f)

    rewritting_query = pd.read_csv("./data/category_rewriting_include_sb_rel_gpt_0715.csv")

    return input_jg, jg_sb_dict, ref_sb, idx_sb_dict, standard_jg_list, jg_category, rewritting_query


def load_company_list(companies=str):
        '''
        주어진 회사 리스트를 불러오는 함수
        input:
            companies: str, 회사 리스트 (ex: 1,1149,1981,2541)

        output:
            comp: list, 회사 리스트의 각 줄을 저장한 리스트
        '''
        comp = []

        if companies == 'all.txt':
            with open(f"./data/{companies}", "r") as f:
                for line in f:
                    comp.append(line.strip())
        else:
            comp = companies.split(',')
        return comp