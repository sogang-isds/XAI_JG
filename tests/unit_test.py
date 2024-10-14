import os
import unittest
from logger import logger

from common import APP_ROOT
from utils.splitter import JeongguanSplitterText
from utils.utils import save_to_json


class TestLLM(unittest.TestCase):
    def setUp(self):
        pass
    
    def test_split_jeongguan(self):
        pass
    
    def test_split_jeongguan_and_save(self):
        file_dir = os.path.join(APP_ROOT, 'data/raw_text')
        out_dir = os.path.join(APP_ROOT, 'tmp/test')
        os.makedirs(out_dir, exist_ok=True)
        
        normal_files = ['1.txt']

        file = normal_files[0]

        file_path = os.path.join(file_dir, file)
        file = os.path.basename(file_path)

        splitter = JeongguanSplitterText(file_path, verbose=True)
        documents = splitter.get_document(sub_chapter=True)
        # print(documents)

        out_file = os.path.join(out_dir, f'{file}.json')
        save_to_json(documents, out_file)
        self.assertTrue(os.path.exists(out_file))
        logger.info(f'File saved: {out_file}')