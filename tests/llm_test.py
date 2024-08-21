import os
import time
import unittest
import re
import pandas as pd
import json

from codes.jb_import_file import (
    getting_bm25_with_cosine_sim,
    open_vector,
    remove_first_match,
    get_jg_value,
    replace_jg_value,
    find_law_content,
    map_law_to_sb_dict,
    extract_clause_number,
)
from codes.jb_use_files import DataCache
from codes.llm import LawAdvisorLLM, generate_category_text, generate_paragraph_vectors
from common import APP_ROOT
from config import GPT_MODEL
from utils.utils import load_json


class TestLLM(unittest.TestCase):
    def setUp(self):
        # Set OpenAI environment variables

        self.gpt_model = GPT_MODEL
        self.law_llm = LawAdvisorLLM(model_name=self.gpt_model)

    def test_llm_langchain_generate_all(self):
        input_file = os.path.join(APP_ROOT, "data/company/0_list_jo.json")

        filename = os.path.basename(input_file)
        cache_dir = os.path.join(APP_ROOT, "data_cache", filename)

        vector_file = os.path.join(cache_dir, "paragraph_embedding.pkl")

        input_jg = load_json(input_file)

        (
            jg_sb_dict,
            ref_sb,
            idx_sb_dict,
            standard_jg_list,
            jg_category,
            rewritting_query,
            sb_law,
            sb_law_dict,
        ) = DataCache.load_data()

        jo_text_list = list(input_jg.values())
        paragraph_vectors = generate_paragraph_vectors(jo_text_list, vector_file)

        filter_input_jg = []
        pattern = r"\s*제\d+조(?:의\d+)?\s*\("
        corpus = list(jg_category.keys())

        for i in range(len(input_jg)):
            filter_input_jg.append(remove_first_match(input_jg[str(i)], pattern))

        doc_vectors = open_vector(
            os.path.join(
                APP_ROOT,
                "data/embedding_category_rewriting_include_sb_all_gpt_0802.txt",
            )
        )

        search_index_list = getting_bm25_with_cosine_sim(
            corpus, filter_input_jg, paragraph_vectors, doc_vectors
        )
        search_result = []
        for top_list in search_index_list:
            searched_corpus_list = []
            for idx in list(top_list):
                searched_corpus_list.append(corpus[idx])

            search_result.append(searched_corpus_list)

        searched_category_list = []
        for corpus_list in search_result:
            searched_category_list.append(corpus_list)

        for idx, (jo_text, category_list) in enumerate(
            zip(jo_text_list, searched_category_list)
        ):
            category_text = generate_category_text(jg_category, category_list)

        result_category_list = []
        sb_list = []
        sb_content_list = []
        result_advice1 = []
        result_advice2 = []
        result_advice3 = []
        result_advice4 = []
        result_advice5 = []

        for idx, (jo_text, category_list) in enumerate(
            zip(jo_text_list, searched_category_list)
        ):
            category_text = generate_category_text(jg_category, category_list)
            result = self.law_llm.generate_label(jo_text, category_text)

            print(result)
            # self.assertEqual("회사의 상호 및 명칭", result)

            result_category_list.append(result)

            sb_numbers = get_jg_value(result, jg_sb_dict)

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

            result2 = self.law_llm.generate_relative_advice(jo_text, sb, sb_content)
            print(type(result2))
            result_advice1.append(result2["적법성"])
            result_advice2.append(result2["정관과 상법의 비교"])
            result_advice3.append(result2["관련상법 존재 유무"])
            result_advice4.append(result2["타 정관 조항"])
            result_advice5.append(result2["총평"])

            print(result2)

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

        df.to_csv("./langchain_test.csv")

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

        result3 = self.law_llm.generate_absolute_advice(abs_jo)

        with open("./langchain_test_abs.json", "w", encoding="utf-8") as f:
            json.dump(result3, f, ensure_ascii=False, indent=4)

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
