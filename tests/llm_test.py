import os
import time
import unittest
import re
import pandas as pd
import json

from codes.jb_import_file import (
    getting_bm25_with_cosine_sim,
    open_vector,
    get_sb_numbers,
    replace_jg_value,
    find_law_content,
    map_law_to_sb_dict,
    extract_clause_number,
)
from codes.jb_use_files import DataLoader
from codes.legal_advisor import filter_jo_text
from codes.llm import LawAdvisorLLM, generate_category_text, generate_paragraph_vectors
from common import APP_ROOT
from config import GPT_MODEL
from utils.utils import load_json, save_to_json


class TestLLM(unittest.TestCase):
    def setUp(self):
        # Set OpenAI environment variables

        self.gpt_model = GPT_MODEL
        self.law_llm = LawAdvisorLLM(model_name=self.gpt_model)

    def test_llm_langchain_generate_category_label(self):
        _, _, jg_category, _ = DataLoader.load_data()
        jo_text = "제1조(상호) 이 회사는 한국투자증권주식회사(이하 “회사”라 한다)라 한다. 영문으로는 Korea Investment & Securities Co., Ltd.(약칭 “KIS”)라 한다."
        category_list = [
            '제1조 (명칭)이 회사는 주식회사(이하"회사"라고 한다)라고 칭한다.',
            '(전자주주명부의 작성): 회사는 주식회사 등의 규제에 관한 법률 제352조의2에 따라 전자문서로 주주명부(이하 "전자주주명부"라 한다)를 작성할 수 있다. 전자주주명부에는 상법 제352조제1항의 기재사항 외에 주주의 전자우편주소를 포함하여야 한다. 전자주주명부의 비치, 공시 및 열람의 방법에 관한 구체적인 사항은 관련 법령 및 대통령령에 따른다.',
            "【주식매수선택권의 부여】 회사는 정관으로 정하는 바에 따라 주주총회의 결의로 회사의 설립, 경영 및 기술혁신 등에 기여하거나 기여할 수 있는 회사의 이사, 집행임원, 감사 또는 피용자에게 미리 정한 가액으로 신주를 인수하거나 자기의 주식을 매수할 수 있는 권리(이하 “주식매수선택권”이라 한다)를 부여할 수 있다. 다만, 주식매수선택권의 행사가액이 주식의 실질가액보다 낮은 경우 회사는 그 차액을 금전으로 지급하거나 그 차액에 상당하는 자기의 주식을 양도할 수 있다. 주식매수선택권은 회사의 발행주식총수의 100분의 10을 초과할 수 없다. 주식매수선택권의 행사가액은 신주를 발행하는 경우 주식매수선택권의 부여일을 기준으로 한 주식의 실질가액과 주식의 권면액 중 높은 금액 이상이어야 하며, 자기의 주식을 양도하는 경우 주식매수선택권의 부여일을 기준으로 한 주식의 실질가액 이상이어야 한다.",
            "【발기인의 특별이익】\n1. 발기인이 받을 특별이익과 이를 받을 자의 성명은 다음과 같다: (특별이익의 내용 및 수혜자 성명 기재)",
            "제2조 (목적)본 회사는 다음 각 호의 사업을 영위함을 목적으로 한다.\n\n1. \n\n2. \n\n3. \n\n...\n\n10.",
        ]
        category_text = generate_category_text(jg_category, category_list)
        category_result = self.law_llm.generate_category_label(jo_text, category_text)

        self.assertEqual("회사의 상호 및 명칭", category_result)

    def test_llm_langchain_generate_relative_advice(self):
        jo_text = "제1조(상호) 이 회사는 한국투자증권주식회사(이하 “회사”라 한다)라 한다. 영문으로는 Korea Investment & Securities Co., Ltd.(약칭 “KIS”)라 한다."
        sb = "제19조(회사의 상호)\n회사의 상호에는 그 종류에 따라 합명회사, 합자회사, 유한책임회사, 주식회사 또는 유한회사의 문자를 사용하여야 한다."
        sb_content = "\n"
        rel_result = self.law_llm.generate_relative_advice(jo_text, sb, sb_content)

        self.assertIn("적법성", rel_result)
        self.assertIn("정관과 상법의 비교", rel_result)
        self.assertIn("관련상법 존재 유무", rel_result)
        self.assertIn("타 정관 조항", rel_result)
        self.assertIn("총평", rel_result)

    def test_llm_langchain_generate_all(self):
        input_file = os.path.join(APP_ROOT, "data/company/0_list_jo.json")

        filename = os.path.basename(input_file)
        cache_dir = os.path.join(APP_ROOT, "data_cache/test", filename)
        os.makedirs(cache_dir, exist_ok=True)

        vector_file = os.path.join(cache_dir, "paragraph_embedding.pkl")

        input_jg = load_json(input_file)

        (jg_sb_dict, ref_sb, jg_category, sb_law) = DataLoader.load_data()

        jo_text_list = list(input_jg.values())
        paragraph_vectors = generate_paragraph_vectors(jo_text_list, vector_file)

        filtered_jo_text_list = filter_jo_text(jo_text_list)

        corpus = list(jg_category.keys())

        doc_vectors = open_vector(
            os.path.join(
                APP_ROOT,
                "data/embedding_category_rewriting_include_sb_all_gpt_0802.txt",
            )
        )

        search_index_list = getting_bm25_with_cosine_sim(
            corpus, filtered_jo_text_list, paragraph_vectors, doc_vectors
        )
        searched_results = []
        for top_list in search_index_list:  # top_list: 5개의 상위 인덱스
            searched_corpus_list = []
            for idx in list(top_list):
                searched_corpus_list.append(corpus[idx])

            searched_results.append(searched_corpus_list)

        result_category_list = []
        sb_list = []
        sb_content_list = []
        result_advice1 = []
        result_advice2 = []
        result_advice3 = []
        result_advice4 = []
        result_advice5 = []

        for idx, (jo_text, category_list) in enumerate(
            zip(jo_text_list, searched_results)
        ):
            category_text = generate_category_text(jg_category, category_list)
            category_result = self.law_llm.generate_category_label(
                jo_text, category_text
            )

            result_category_list.append(category_result)

            sb_numbers = get_sb_numbers(category_result, jg_sb_dict)

            ref_sb_dict = {}
            for line in ref_sb:
                match = re.match(r"(제\d+조의?\d*)", line)
                if match:
                    ref_sb_dict[match.group(1)] = line
            sb = replace_jg_value(sb_numbers, ref_sb_dict)

            sb_list.append(sb)

            sb_content = find_law_content(
                map_law_to_sb_dict(extract_clause_number(sb)), sb_law
            )
            sb_content_list.append(sb_content)

            rel_result = self.law_llm.generate_relative_advice(jo_text, sb, sb_content)

            result_advice1.append(rel_result["적법성"])
            result_advice2.append(rel_result["정관과 상법의 비교"])
            result_advice3.append(rel_result["관련상법 존재 유무"])
            result_advice4.append(rel_result["타 정관 조항"])
            result_advice5.append(rel_result["총평"])

        df = pd.DataFrame()
        df["입력 정관"] = jo_text_list
        df["카테고리"] = result_category_list
        df["관련 상법"] = sb_list
        df["관련 상법시행령"] = sb_content_list
        df["적법성"] = result_advice1
        df["정관과 상법의 비교"] = result_advice2
        df["관련상법 존재 유무"] = result_advice3
        df["타 정관 조항"] = result_advice4
        df["총평"] = result_advice5

        result_path = os.path.join(cache_dir, "final_result.csv")
        df.to_csv(result_path)

        ### 절대적 기재사항 조언 파트 ###
        abs_cate_list = [
            "회사의 상호 및 명칭",
            "회사의 목적",
            "회사의 소재지",
            "회사의 공고방법",
            "회사가 발행할 주식의 총수",
            "회사가 액면주식을 발행하는 경우 1주의 금액",
            "회사의 설립시에 발행하는 주식의 총수",
            "발기인의 성명, 주소, 주민등록번호",
        ]

        abs_jo = ""

        for idx, categories in enumerate(abs_cate_list):
            for cate in categories.split(","):
                if cate in result_category_list:
                    abs_jo += "#" + jo_text_list[idx] + "\n"

        abs_result = self.law_llm.generate_absolute_advice(abs_jo)

        result_path = os.path.join(cache_dir, "abs_result.json")
        save_to_json(abs_result, result_path)

    def test_llm_fallback(self):
        from langchain_openai import ChatOpenAI
        from openai import RateLimitError
        import httpx
        from unittest.mock import patch

        request = httpx.Request("GET", "/")
        response = httpx.Response(200, request=request)
        error = RateLimitError("rate limit", response=response, body="")

        openai_llm = ChatOpenAI(max_retries=0)

        retry_count = 3
        retry_wait = 5

        true_count = retry_count
        error_count = 0

        with patch(
            "openai.resources.chat.completions.Completions.create", side_effect=error
        ):
            while retry_count > 0:
                try:
                    print(openai_llm.invoke("Why did the chicken cross the road?"))
                except RateLimitError:
                    print("Hit error")
                    error_count += 1
                    time.sleep(retry_wait)
                else:
                    break

                retry_count -= 1

        self.assertEqual(true_count, error_count)
