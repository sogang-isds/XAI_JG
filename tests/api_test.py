from pprint import pprint
import unittest
from urllib.parse import urljoin

import requests

from config import SERVICE_URL
from error_code import ErrorCode


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.url = SERVICE_URL
        self.auth_token = ""

    def test_dummy_callback(self):
        url = urljoin(self.url, "callback_test")

        data = {
            'uid': 'test',
        }

        try:
            response = requests.post(
                url, headers={"Authorization": self.auth_token}, data=data, verify=False
            )
        except requests.exceptions.ConnectionError as e:
            print(f"ConnectionError: {e}")
            return False

        # 200 OK
        if response.status_code != 200:
            print(response.text)
            self.assertEqual(200, response.status_code)

        res = response.json()

        self.assertEqual(ErrorCode.SUCCESS.code, res["code"])

        pprint(res)
