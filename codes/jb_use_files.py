import os

from common import APP_ROOT
from utils.utils import load_json


class DataLoader:
    @staticmethod
    def load_data():
        """
        회사에 따라 새로운 파일을 업로드 하는 경우, 해당 파일 및 공통 사용 파일을 불러오는 함수

        input:
            없음

        output:
            jg_sb_dict: dict, 상법 데이터
            ref_sb: dict, 상법 본문
            jg_category: dict, 카테고리 태깅
            sb_law: dict, 상법 시행령
        """
        jg_sb_dict = load_json(os.path.join(APP_ROOT, "data/기재사항_final.json"))
        ref_sb = load_json(os.path.join(APP_ROOT, "data/sangbub_jo_prompt.json"))
        jg_category = load_json(
            os.path.join(
                APP_ROOT, "data/category_rewriting_include_sb_rel_gpt_0802.json"
            )
        )
        sb_law = load_json(os.path.join(APP_ROOT, "data/law_articles.json"))

        return (jg_sb_dict, ref_sb, jg_category, sb_law)

    @staticmethod
    def load_company_list(companies=str):
        """
        주어진 회사 리스트를 불러오는 함수
        input:
            companies: str, 회사 리스트 (ex: 1,1149,1981,2541)

        output:
            comp: list, 회사 리스트의 각 줄을 저장한 리스트
        """
        comp = []

        if companies == "all.txt":
            with open(f"./data/{companies}", "r") as f:
                for line in f:
                    comp.append(line.strip())
        else:
            comp = companies.split(",")
        return comp
