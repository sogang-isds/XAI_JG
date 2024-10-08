import os
import time
import unittest

from codes.jb_use_files import DataLoader
from codes.legal_advisor import LegalAdvisor
from codes.llm import LawAdvisorLLM, generate_category_text
from common import APP_ROOT
from config import GPT_MODEL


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
            "제2조 (목적)본 회사는 다음 각 호의 사업을 영위함을 목적으로 한다.\n\n1. \n\n2. \n\n3. \n\n...\n\n10.",
            "【회사 존립기간 및 해산사유】 1. 회사의 존립기간은 정관에 별도로 정하지 않는 한 무기한으로 한다. 2. 회사는 다음의 사유로 해산한다. 1) 상법 제227조제1호, 제4호 내지 제6호에 정한 사유 2) 상법 제530조의2의 규정에 의한 회사의 분할 또는 분할합병 3) 주주총회의 결의",
            "제3조(발기인의 성명과 주소) 당 회사의 설립 발기인의 성명, 주민등록번호와 주소는 이 정관 말미에 기재한다. 발기인의 성명 및 주소는 다음과 같다. 발기인 A: [주소], 발기인 B: [주소]",
            "제6조 (발행할 주식의 총수)회사가 발행할 주식의 총수는 일억주로 한다.",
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
        self.assertIn("정관과 법령의 비교", rel_result)
        self.assertIn("관련법령 존재 유무", rel_result)
        self.assertIn("타 정관 조항", rel_result)
        self.assertIn("총평", rel_result)

    def test_llm_langchain_generate_all(self):
        input_file = os.path.join(APP_ROOT, "data/company/0_list_jo.json")

        filename = os.path.basename(input_file)
        cache_dir = os.path.join(APP_ROOT, "data_cache/test", filename)
        os.makedirs(cache_dir, exist_ok=True)

        advisor = LegalAdvisor(input_file, cache_dir=cache_dir, gpt_model=GPT_MODEL)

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
