import os
import time
import unittest

from codes.jb_import_file import generate_label, getting_bm25_with_cosine_sim, open_vector, remove_first_match
from codes.jb_use_files import DataCache
from codes.llm import LawAdvisorLLM, generate_paragraph_vectors
from common import APP_ROOT
from config import GPT_MODEL
from utils.utils import load_json


class TestLLM(unittest.TestCase):
    def setUp(self):
        # Set OpenAI environment variables
        
        self.gpt_model = GPT_MODEL
        self.law_llm = LawAdvisorLLM(model_name=self.gpt_model)

    def test_llm_langchain_generate_label(self):
        input_file = os.path.join(APP_ROOT, 'data/company/1_list_jo.json')
        
        filename = os.path.basename(input_file)
        cache_dir = os.path.join(APP_ROOT, 'data_cache', filename)
        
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
        
        text_list = list(input_jg.values())
        paragraph_vectors = generate_paragraph_vectors(text_list, vector_file)
        
        filter_input_jg = []
        pattern = r"\s*제\d+조(?:의\d+)?\s*\("
        standard_idx_list = [0, 1, 2, 3, 5, 6, 7, 53]
        corpus = [standard_jg_list[str(i)] for i in standard_idx_list]
        corpus += list(rewritting_query["generated 조항"])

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
        result_list = [[], [], [], [], []]

        for tmp_list in search_index_list:
            for i in range(5):
                result_list[i].append(corpus[tmp_list[i]])
                
        category_list = []
        for i in range(len(result_list[0])):
            tmp_idx_list = [result_list[j][i] for j in range(5)]
            category_list.append(tmp_idx_list)
        
        for idx, text in enumerate(text_list):
            # tmp_result = generate_label("gpt-4o", text, category_list[idx], jg_category)
            result = self.law_llm.generate_label(text, category_list[idx], jg_category)

            print(result)
            self.assertEqual('회사의 상호 및 명칭', result)
            break
            
        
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

        with patch("openai.resources.chat.completions.Completions.create", side_effect=error):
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