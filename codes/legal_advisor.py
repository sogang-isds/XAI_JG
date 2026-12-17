import re
import os
import concurrent
import time
import pandas as pd

from codes.llm import LawAdvisorLLM, generate_category_text, generate_paragraph_vectors
from logger import logger
from utils.utils import load_json, save_to_json
from .jb_import_file import *
from .jb_use_files import *
import pickle


def filter_jo_text(jo_text_list):
    pattern = r"\s*제\d+조(?:의\d+)?\s*\("
    filtered_jo_list = []
    for jo_text in jo_text_list:
        filtered_jo_list.append(remove_first_match(jo_text, pattern))

    return filtered_jo_list


class LegalAdvisor:
    def __init__(
        self,
        input_file=None,
        input_data=None,
        is_public_company=True,
        cache_dir="tmp",
        gpt_model="gpt-4o",
        doc_vector_file="data/category_to_jo_result_embedding_0830.pkl",
    ):
        self.gpt_model = gpt_model
        self._law_llm = None  # created on first use so cached results need no API key

        # 캐시 디렉토리 생성
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        self.is_public_company = is_public_company
        self.doc_vector_file = doc_vector_file
        self.is_analyzed = False
        self.abs_result = None  # 절대적 기재사항 조언 결과
        self.abs_indices = []  # 절대적 기재사항에 해당하는 조항 인덱스
        self.df_cache = None  # 상대적 기재사항 조언 결과

        self.cache_file = os.path.join(self.cache_dir, f"cache_result.csv")
        self.vector_file = os.path.join(self.cache_dir, "paragraph_embedding.pkl")
        self.rewrite_vector_file = os.path.join(
            self.cache_dir, "paragraph_rewrite_embedding.pkl"
        )
        self.abs_file = os.path.join(self.cache_dir, "abs_result.json")
        self.abs_indices_file = os.path.join(self.cache_dir, "abs_indices.json")
        self.advice_cache_file = os.path.join(self.cache_dir, "advice_cache.pkl")
        self.rewrite_cache_file = os.path.join(self.cache_dir, "rewrite_cache.pkl")

        """
        # 데이터 로드
        """
        if input_data:
            self.input_jg = input_data
        elif input_file:
            self.input_jg = load_json(input_file)
        else:
            raise ValueError("input_data 또는 input_file 중 하나를 제공해야 합니다.")
        self.jo_text_list = list(self.input_jg.values())

        self.category_group_list = load_json("data/category_list.json")

        self.public_category_list = [
            "사외 이사의 선임",
            "이사의 임기",
            "이사의 수",
            "감사위원회 설치",
            "감사위원회위원 선임 및 해임 시 의결권 제한비율",
            "주식매수선택권의 부여",
            "이사회 결의에 의한 주식매수선택권 부여",
        ]  # 상장사 처리를 위한 카테고리

        jg_sb_dict, ref_sb, rewritten_jg, sb_law = DataLoader.load_data()
        self.jg_sb_dict = jg_sb_dict
        self.ref_sb = ref_sb
        self.rewritten_jg = rewritten_jg
        self.sb_law = sb_law

        self.corpus_list = self.rewritten_jg["generated 조항"].to_list()
        self.category_list = self.rewritten_jg["Details"].to_list()

        logger.info("Loading vector data...")
        self.load_doc_vectors()

    @property
    def law_llm(self):
        if self._law_llm is None:
            self._law_llm = LawAdvisorLLM(model_name=self.gpt_model)
        return self._law_llm

    def load_doc_vectors(self):
        self.doc_vectors = np.array(pickle.load(open(self.doc_vector_file, "rb")))

    def get_jo_indices(self):
        return list(self.input_jg.keys())

    def predict_cagegory_label(self, jo_text, category_name_list):
        category_text = generate_category_text(category_name_list)
        category_result = self.law_llm.generate_category_label(jo_text, category_text)

        return category_result

    def parallel_predict_category_label(self, jo_text_list, category_list):
        results = [None] * len(jo_text_list)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            # 입력 리스트와 인덱스를 함께 전달
            futures = {
                executor.submit(
                    self.predict_cagegory_label, jo_text, category_name_list
                ): i
                for i, (jo_text, category_name_list) in enumerate(
                    zip(jo_text_list, category_list)
                )
            }

            # 결과를 순서대로 저장
            for future in concurrent.futures.as_completed(futures):
                index = futures[future]
                results[index] = future.result()

        return results

    def predict_cagegory_labels(
        self, jo_text_list, searched_category_list, do_parallel=True
    ):
        if do_parallel:
            result_category_list = self.parallel_predict_category_label(
                jo_text_list, searched_category_list
            )
        else:
            result_category_list = []
            for jo_text, category_name_list in zip(
                jo_text_list, searched_category_list
            ):
                category_text = generate_category_text(category_name_list)
                category_result = self.law_llm.generate_category_label(
                    jo_text, category_text
                )
                result_category_list.append(category_result)

        return result_category_list

    def generate_abs_result(self, category_list):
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
        self.abs_indices = []

        for idx, categories in enumerate(category_list):
            for cate in categories.split("#"):
                if cate in abs_cate_list:
                    abs_jo += "#" + self.jo_text_list[idx] + "\n"
                    self.abs_indices.append(idx)

        abs_result = self.law_llm.generate_absolute_advice(abs_jo)

        return abs_result

    def process_abs_result(self):
        # 정관 조항을 이용하여 카테고리 검색
        start_time = time.time()

        logger.info("Generating paragraph vectors...")
        paragraph_vectors = generate_paragraph_vectors(
            self.jo_text_list, self.vector_file
        )

        searched_category_list = self.search_category_jg(
            self.jo_text_list, paragraph_vectors
        )
        logger.info(
            f"Search category time: {time.time() - start_time:.2f} seconds, result_length: {len(searched_category_list)}"
        )

        do_parallel = True

        # 카테고리 예측 수행
        result_category_list = self.predict_cagegory_labels(
            self.jo_text_list, searched_category_list, do_parallel
        )

        abs_result = self.generate_abs_result(result_category_list)
        return abs_result

    def parallel_rewrite_junyong(self, jo_list):
        results = [None] * len(jo_list)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            # 입력 리스트와 인덱스를 함께 전달
            futures = {
                executor.submit(self.rewrite_junyong, jo): i
                for i, jo in enumerate(jo_list)
            }

            for future in concurrent.futures.as_completed(futures):
                index = futures[future]
                results[index] = future.result()  # 입력 순서대로 결과 저장

        return results

    def rewrite_junyong(self, jo, do_rewrite=True):
        if "준용" in jo and do_rewrite:
            rewritting_result, junyong_jo = self.rewritting_junyong(jo)

            output_dict = {
                "rewritting_result": rewritting_result,  # 재작성 결과
                "junyong_bool": True,  # 준용 여부
                "junyong_jo": junyong_jo,  # 준용한 정관 조항
            }
        else:
            output_dict = {
                "rewritting_result": jo,  # 재작성 결과
                "junyong_bool": False,  # 준용 여부
                "junyong_jo": "",  # 준용한 정관 조항
            }

        return output_dict

    def rewritting_junyong(self, jo):
        """
        준용한다는 표현이 있는 조항이 있을 경우 해당 조의 원문을 참조하여 원문의 내용이 포함되도록 조항을 재작성하는 함수
        """

        pattern = r"제\s?\d+\s?조(?:의\s?\d+)?"
        target_lines = ""
        for jo_splited in jo.split("\n"):
            if "준용" in jo_splited:
                target_lines += jo_splited + "\n"
        matches = re.findall(pattern, target_lines)
        if len(matches) != 0:
            junyong_jo_numbers = matches
        else:
            return jo, ""

        junyong_target = ""

        for original_jg in self.jo_text_list:
            for junyong_jo_number in junyong_jo_numbers:
                if original_jg.replace(" ", "").startswith(
                    junyong_jo_number.replace(" ", "")
                ):
                    if jo != original_jg:
                        junyong_target += original_jg + "\n\n"

        rewritting_result = self.law_llm.rewrite_junyong(jo, junyong_target)
        rewritting_result = rewritting_result["재작성 조항"]

        return rewritting_result, junyong_target

    def search_category_jg(self, text_list, paragraph_vectors):
        """
        카테고리 검색을 수행하는 메소드
        """
        searched_index_list = getting_bm25_with_cosine_sim(
            self.corpus_list,
            text_list,
            paragraph_vectors,
            self.doc_vectors,
        )

        searched_category_list = []  # 검색된 카테고리명 리스트
        for top_list in searched_index_list:
            category_name_list = []
            for idx in list(top_list):
                category_name_list.append(self.category_list[idx])

            searched_category_list.append(category_name_list)

        return searched_category_list

    def generate_advice(self, jo_text, category_result, junyong_bool):
        """
        조항별로 변호사 조언을 생성하는 메소드
        """
        if junyong_bool:
            sb_numbers = get_sb_numbers(category_result, self.jg_sb_dict)
        else:
            sb_numbers = get_sb_numbers_base(category_result, self.jg_sb_dict)

        ref_sb_dict = {}
        for line in self.ref_sb:
            match = re.match(r"(제\d+조의?\d*)", line)
            if match:
                ref_sb_dict[match.group(1)] = line
        sb = replace_jg_value(sb_numbers, ref_sb_dict)

        sb_content = find_law_content(
            map_law_to_sb_dict(extract_clause_number(sb)), self.sb_law
        )

        """
        # 상장사 여부에 따른 조건처리
        """
        public_condition = None

        # 일부 카테고리에 대해 상장사 여부에 따라 다른 프롬프트를 제공
        if category_result in self.public_category_list:
            if self.is_public_company:
                public_condition = True
            else:
                public_condition = False

        rel_result = self.law_llm.generate_relative_advice(
            jo_text, sb, sb_content, public_condition=public_condition
        )

        return sb, sb_content, rel_result

    def parallel_generate_advice(
        self, filtered_jo_text_list, searched_category_list, junyong_bool
    ):
        """
        병렬처리: 조항별로 변호사 조언을 생성하는 메소드
        """
        results = [None] * len(filtered_jo_text_list)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            # 입력 리스트와 인덱스를 함께 전달
            futures = {
                executor.submit(
                    self.generate_advice, jo_text, category_name_list, junyong_bool
                ): i
                for i, (jo_text, category_name_list, junyong_bool) in enumerate(
                    zip(filtered_jo_text_list, searched_category_list, junyong_bool)
                )
            }

            # 결과를 순서대로 저장
            for future in concurrent.futures.as_completed(futures):
                index = futures[future]
                results[index] = future.result()

        return results

    def generate_advices(self):
        """
        모든 조항에 대한 변호사 조언을 생성하는 메소드
        """
        result_category_list = []
        sb_list = []
        sb_content_list = []
        result_advice1 = []
        result_advice2 = []
        result_advice3 = []
        result_advice4 = []
        result_advice5 = []
        result_advice6 = []

        do_parallel = True

        #
        # 재작성된 정관을 이용하여 카테고리 검색
        #
        logger.info("Generating rewritten paragraph vectors...")
        paragraph_vectors = generate_paragraph_vectors(
            self.filtered_jo_text_list, self.rewrite_vector_file
        )

        searched_category_list = self.search_category_jg(
            self.filtered_jo_text_list, paragraph_vectors
        )

        # 카테고리 예측 수행
        result_category_list = self.predict_cagegory_labels(
            self.filtered_jo_text_list, searched_category_list, do_parallel
        )

        if os.path.exists(self.advice_cache_file):
            advice_results = pickle.load(open(self.advice_cache_file, "rb"))
        else:
            if do_parallel:
                advice_results = self.parallel_generate_advice(
                    self.filtered_jo_text_list,
                    result_category_list,
                    self.junyong_bool,
                )
            else:
                advice_results = []
                for jo_text, category_result, junyong_bool in zip(
                    self.filtered_jo_text_list,
                    result_category_list,
                    self.junyong_bool,
                ):
                    advice_results.append(
                        self.generate_advice(jo_text, category_result, junyong_bool)
                    )

            # cache 파일 저장
            pickle.dump(advice_results, open(self.advice_cache_file, "wb"))

        for idx, (sb, sb_content, rel_result) in enumerate(advice_results):
            sb_list.append(sb)
            sb_content_list.append(sb_content)

            result_advice1.append(rel_result["적법성"])
            result_advice2.append(rel_result["정관과 법령의 비교"])
            result_advice3.append(rel_result["관련법령 존재 유무"])
            result_advice4.append(rel_result["타 정관 조항"])
            result_advice5.append(rel_result["총평"])
            result_advice6.append(rel_result["적법 여부"])

        df = pd.DataFrame()
        df["입력 정관"] = self.jo_text_list
        df["준용 재작성 결과"] = self.rewritting_results
        df["준용 여부"] = self.junyong_bool
        df["준용한 정관 조항"] = self.junyong
        df["카테고리"] = result_category_list
        df["관련 상법"] = sb_list
        df["관련 상법시행령"] = sb_content_list
        df["적법성"] = result_advice1
        df["정관과 법령의 비교"] = result_advice2
        df["관련법령 존재 유무"] = result_advice3
        df["타 정관 조항"] = result_advice4
        df["총평"] = result_advice5
        df["적법 여부"] = result_advice6
        df["수정 및 권고사항"] = ""
        df["총평 2"] = ""

        logger.info("Generating final advice...")
        # 각 카테고리별로 리스트를 생성하고 함수를 호출하고, 결과를 바로 처리
        for i, stock_category_list in enumerate(self.category_group_list):
            sen = ""
            for idx, category in enumerate(df["카테고리"]):
                tmp = category.split("#")[:1]  # list 형태

                # stock_category_list가 tmp를 포함하는지 체크
                if set(tmp) <= set(stock_category_list):
                    sen += f"정관 조항 : {df['입력 정관'][idx]}\n변호사 조언 : {df['총평'][idx]}\n\n"

            sen = sen.strip()
            if len(sen) == 0:
                logger.warning(
                    f"카테고리 {stock_category_list}에 해당하는 조항이 없습니다."
                )
                continue

            # 카테고리별로 조항을 묶어서 변호사 조언을 생성
            res = self.law_llm.generate_categorical_advice(sen, "", "")
            advices_list = res.get("Advices", [])

            if not isinstance(advices_list, list):
                logger.warning(f"데이터 형식이 list가 아님: {advices_list}")
                continue

            for item in advices_list:
                if item.get("reason") == "수정사항이 없습니다.":
                    continue

                수정_정관_제목 = item.get("to_modify_title")
                참고_정관_제목 = item.get("reference_title")
                수정_이유 = item.get("reason")
                print(수정_정관_제목)

                수정_정관_제목 = extract_article_numbers(수정_정관_제목)
                참고_정관_제목 = extract_article_numbers(참고_정관_제목)
                print(수정_정관_제목)

                if len(수정_정관_제목) == 0 or len(참고_정관_제목) == 0:
                    logger.warning(
                        f"수정 또는 참고 정관을 찾을 수 없습니다 - to_modify_title: {수정_정관_제목}, reference_title: {참고_정관_제목}"
                    )
                    continue

                수정_정관_row = find_matching_index(df, 수정_정관_제목)
                참고_정관_row = find_matching_index(df, 참고_정관_제목)

                if 수정_정관_row is None or 참고_정관_row is None:
                    logger.warning(
                        f"수정 또는 참고 정관을 찾을 수 없습니다: {수정_정관_제목}, {참고_정관_제목}"
                    )
                    continue

                df.at[수정_정관_row, "수정 및 권고사항"] = 수정_이유

                jg = f"{df.at[수정_정관_row, '입력 정관']}\n{df.at[수정_정관_row, '총평']}"
                jg_2 = f"{df.at[참고_정관_row, '입력 정관']}\n{df.at[참고_정관_row, '총평']}"

                result = self.law_llm.generate_final_advice(
                    jg=jg, jg_2=jg_2, revision=수정_이유
                )

                if isinstance(result, dict) and "총평 2" in result:
                    df.at[수정_정관_row, "총평"] = result["총평 2"]
                    df.at[수정_정관_row, "적법 여부"] = result["최종 적법 여부"]
                else:
                    logger.warning(f"최종 총평이 없습니다: {result}")

        return df

    def display_results(self, selected_index):
        """
        선택된 인덱스에 대한 결과를 반환하는 메소드
        """
        if self.abs_result is None:
            self.analyze_absolutes()

        if self.df_cache is None:
            self.analyze_relatives()

        idx = int(selected_index)

        jo_text = self.df_cache["입력 정관"][idx]  # 정관 내용
        law_text = self.df_cache["관련 상법"][idx]
        law_text_2 = self.df_cache["관련 상법시행령"][idx]
        advice_text = self.df_cache["총평"][idx]  # 변호사 조언
        jus = self.df_cache["적법 여부"][idx]
        combined_law_text = f"[상법]\n{law_text}\n\n[상법시행령]\n{law_text_2}"

        return (jo_text, combined_law_text, advice_text, self.abs_result, jus)

    def analyze_all(self):
        """
        # 모든 결과를 반환하는 메소드
        """

        if self.abs_result is None:
            self.analyze_absolutes()

        if self.df_cache is None:
            self.analyze_relatives()

    def analyze_absolutes(self):
        """
        # 절대적 기재사항 조언 생성
        """

        logger.info("Generating absolute advice...")
        if os.path.exists(self.abs_file):
            self.abs_result = load_json(self.abs_file)
            if os.path.exists(self.abs_indices_file):
                self.abs_indices = load_json(self.abs_indices_file)
        else:
            start_time = time.time()
            self.abs_result = self.process_abs_result()
            save_to_json(self.abs_result, self.abs_file)
            save_to_json(self.abs_indices, self.abs_indices_file)
            logger.info(f"Absolute advice time: {time.time() - start_time:.2f} seconds")

    def get_absolute_result(self, gradio_update_fn=None):
        """
        # 절대적 기재사항 조언 반환
        """

        if self.abs_result is None:
            self.analyze_absolutes()

        return self.abs_result

    def analyze_relatives(self):
        """
        # 상대적 기재사항 조언 생성
        """

        logger.info("Generating advice...")
        if os.path.exists(self.cache_file):
            logger.info(f"Cache file exists. Loading {self.cache_file}")
            df = pd.read_csv(self.cache_file)

            self.df_cache = df

        else:
            logger.info("Cache file does not exist. Generating advice...")

            logger.info("Rewritting junyong...")
            self.rewritting_results = []
            self.junyong_bool = []
            self.junyong = []

            do_parallel = True
            do_rewrite = True

            if os.path.exists(self.rewrite_cache_file):
                logger.info(
                    f"Rewrite cache file exists. Loading {self.rewrite_cache_file}"
                )
                rewrite_outputs = pickle.load(open(self.rewrite_cache_file, "rb"))
            else:
                if do_parallel and do_rewrite:
                    rewrite_outputs = self.parallel_rewrite_junyong(self.jo_text_list)
                else:
                    rewrite_outputs = []
                    for jo in self.jo_text_list:
                        rewrite_outputs.append(self.rewrite_junyong(jo, do_rewrite))

                # cache 파일 저장
                pickle.dump(rewrite_outputs, open(self.rewrite_cache_file, "wb"))

            # 준용한 조항을 재작성한 결과를 리스트로 저장
            self.rewritting_results = [
                item["rewritting_result"] for item in rewrite_outputs
            ]
            self.junyong_bool = [item["junyong_bool"] for item in rewrite_outputs]
            self.junyong = [item["junyong_jo"] for item in rewrite_outputs]

            # 조 이름의 앞부분이 번호 제거된 텍스트 리스트
            self.filtered_jo_text_list = filter_jo_text(self.rewritting_results)

            df = self.generate_advices()
            self.df_cache = df

            df.to_csv(self.cache_file, index=False)
            excel_file_path = self.cache_file.replace(".csv", ".xlsx")
            df.to_excel(excel_file_path, index=False)

        self.is_analyzed = True
        logger.info("Legal advisor is ready.")

    def get_relative_result(self):
        """
        모든 결과를 반환하는 메소드
        """
        # 결과 분석
        if self.df_cache is None:
            self.analyze_relatives()

        output_list = []

        for idx, row in self.df_cache.iterrows():
            jo_text = row["입력 정관"]
            law_text = row["관련 상법"]
            law_text_2 = row["관련 상법시행령"]
            advice_text = row["총평"]
            jus = row["적법 여부"]

            output_dict = {
                "paragraph": jo_text,
                "related_law": law_text,
                "related_law2": law_text_2,
                "legal_advice": advice_text,
                "legality": jus,
            }
            output_list.append(output_dict)

        return output_list
