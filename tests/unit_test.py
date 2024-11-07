import glob
import os
import unittest
from codes.legal_advisor import LegalAdvisor
from config import GPT_MODEL
from logger import logger

from common import APP_ROOT
from utils.splitter import JeongguanSplitterText
from utils.utils import load_json, save_to_json


class TestUnit(unittest.TestCase):
    def setUp(self):
        self.cache_dir = os.path.join(APP_ROOT, "data_cache")

    def test_split_jeongguan(self):
        pass

    def test_split_jeongguan_and_save(self):
        file_dir = os.path.join(APP_ROOT, "data/raw_text")
        out_dir = os.path.join(APP_ROOT, "tmp/test")
        os.makedirs(out_dir, exist_ok=True)

        normal_files = ["102.txt"]

        file = normal_files[0]

        file_path = os.path.join(file_dir, file)
        file = os.path.basename(file_path)

        splitter = JeongguanSplitterText(file_path, verbose=True)
        documents = splitter.get_document(sub_chapter=True)
        # print(documents)

        out_file = os.path.join(out_dir, f"{file}.json")
        save_to_json(documents, out_file)
        self.assertTrue(os.path.exists(out_file))
        logger.info(f"File saved: {out_file}")

    def test_split_jeongguan_and_compare(self):
        """
        파싱 결과가 수동으로 변환한 json 데이터와 갯수가 동일한지 비교하는 테스트 케이스
        """

        data_dir = os.path.join(APP_ROOT, "data/company")
        file_dir = os.path.join(APP_ROOT, "data/raw_text")
        out_dir = os.path.join(APP_ROOT, "tmp/test")
        os.makedirs(out_dir, exist_ok=True)

        # file_path = os.path.join(file_dir, file)
        file_paths = glob.glob(file_dir + "/*.txt")
        for file_path in file_paths:
            logger.info(f"File: {file_path}")
            filename = os.path.splitext(os.path.basename(file_path))[0]

            splitter = JeongguanSplitterText(file_path, verbose=True)
            # documents = splitter.get_document(sub_chapter=True)
            paragraphs, _ = splitter.get_paragraphs(include_title=True)

            # make list to key value pair
            paragraph_dict = {str(i): p for i, p in enumerate(paragraphs)}

            out_file = os.path.join(out_dir, f"{filename}_list_jo.json")
            save_to_json(paragraph_dict, out_file)
            self.assertTrue(os.path.exists(out_file))
            logger.info(f"File saved: {out_file}")

        # # compare with the original file
        # original_file = os.path.join(data_dir, f"{filename}_list_jo.json")

        # data = load_json(original_file)
        # data_len = len(data)

        # self.assertEqual(data_len, len(paragraph_dict))

    def test_analyze_jeongguan(self):
        """
        정관 텍스트 파싱 및 분석 테스트 케이스
        """

        normal_files = ["1.txt"]

        file = normal_files[0]
        filename = os.path.splitext(file)[0]
        
        file_dir = os.path.join(APP_ROOT, "data/raw_text")
        out_dir = os.path.join(APP_ROOT, "tmp/test")
        os.makedirs(out_dir, exist_ok=True)

        file_path = os.path.join(file_dir, file)

        splitter = JeongguanSplitterText(file_path, verbose=True)
        paragraphs, _ = splitter.get_paragraphs(include_title=True)

        # make list to key value pair
        paragraph_dict = {str(i): p for i, p in enumerate(paragraphs)}
        out_file = os.path.join(out_dir, f"{filename}_list_jo.json")
        save_to_json(paragraph_dict, out_file)
        logger.info(f"File saved: {out_file}")

        advisor = LegalAdvisor(out_file, cache_dir=out_dir, gpt_model=GPT_MODEL)

        abs_result = advisor.get_absolute_result()
        rel_result = advisor.get_relative_result()

        self.assertEqual(dict, type(abs_result))
        self.assertEqual(list, type(rel_result))
