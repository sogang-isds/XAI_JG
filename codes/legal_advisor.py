import re
import os
import pandas as pd

from codes.llm import LawAdvisorLLM, generate_category_text, generate_paragraph_vectors
from utils.utils import load_json, save_to_json
from codes.graph import LangGraph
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
    def __init__(self, input_file, cache_dir="tmp", gpt_model="gpt-4o"):
        self.law_llm = LawAdvisorLLM(model_name=gpt_model)

        # 캐시 디렉토리 생성
        filename = os.path.basename(input_file)
        self.cache_dir = os.path.join(cache_dir, filename)
        os.makedirs(self.cache_dir, exist_ok=True)

        self.cache_file = os.path.join(self.cache_dir, f"cache_result.csv")
        self.vector_file = os.path.join(self.cache_dir, "paragraph_embedding.pkl")
        self.abs_file = os.path.join(self.cache_dir, "abs_result.json")

        self.input_jg = load_json(input_file)
        self.jo_text_list = list(self.input_jg.values())

        self.paragraph_vectors = generate_paragraph_vectors(
            self.jo_text_list, self.vector_file
        )

        self.rewritting_results = []
        self.junyong_bool = []
        self.junyong = []
        for jo in self.jo_text_list:
            if "준용" in jo:
                rewritting_result, junyong_jo = self.rewritting_junyong(jo)
                self.rewritting_results.append(rewritting_result)
                self.junyong_bool.append(True)
                self.junyong.append(junyong_jo)
            else:
                self.rewritting_results.append(jo)
                self.junyong_bool.append(False)
                self.junyong.append("")

        # 조 이름의 앞부분이 번호 제거된 텍스트 리스트
        self.filtered_jo_text_list = filter_jo_text(self.rewritting_results)

        self.doc_vectors = np.array(
            pickle.load(open("./data/category_to_jo_result_embedding_0830.pkl", "rb"))
        )

        if os.path.exists(self.cache_file):
            df = pd.read_csv(self.cache_file)
            self.data_cache = (
                df["입력 정관"],
                df["관련 상법"],
                df["관련 상법시행령"],
                df["적법성"],
                df["정관과 법령의 비교"],
                df["관련법령 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
                df["총평 2"],
                df["적법 여부"],
            )
            self.abs_result = load_json(self.abs_file)

        else:
            df, abs_result = self.generate_advice()
            self.data_cache = (
                df["입력 정관"],
                df["관련 상법"],
                df["관련 상법시행령"],
                df["적법성"],
                df["정관과 법령의 비교"],
                df["관련법령 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
                df["총평 2"],
                df["적법 여부"],
            )
            df.to_csv(self.cache_file, index=False)
            self.abs_result = abs_result

    def get_jo_indices(self):
        return [str(i) for i in self.data_cache[0].index]

    def rewritting_junyong(self, jo):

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

    def generate_advice(self):
        (jg_sb_dict, ref_sb, rewritten_jg, sb_law) = DataLoader.load_data()

        corpus = rewritten_jg["generated 조항"].to_list()

        search_index_list = getting_bm25_with_cosine_sim(
            corpus, self.filtered_jo_text_list, self.paragraph_vectors, self.doc_vectors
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
        result_advice6 = []

        for idx, (jo_text, category_list, junyong_bool) in enumerate(
            zip(self.filtered_jo_text_list, searched_results, self.junyong_bool)
        ):
            category_text = generate_category_text(rewritten_jg, category_list)
            category_result = self.law_llm.generate_category_label(
                jo_text, category_text
            )

            result_category_list.append(category_result)

            if junyong_bool:
                sb_numbers = get_sb_numbers(category_result, jg_sb_dict)
            else:
                sb_numbers = get_sb_numbers_base(category_result, jg_sb_dict)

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

        ## 카테고리 리스트 생성
        category_lists = [
            [
                "회사가 액면주식을 발행하는 경우 1주의 금액",
                "회사의 설립시에 발행하는 주식의 총수",
            ],
            [
                "이익배당",
                "주식의 종류",
                "사채권 전자등록",
                "주식의 전자등록",
                "이익의 처분방법",
                "주식의 소각",
            ],
            [
                "전환사채의 발행",
                "종류주식을 발행하는 경우 주식전환에 관한 종류주식 발행",
                "주식매수선택권의 부여",
                "신주인수권부사채의 발행",
                "이사회 결의에 의한 주식매수선택권 부여",
                "종류주식을 발행하는 경우 우선배당에 관한 종류주식 발행",
                "사채의 발행",
            ],
            ["이익의 처분방법", "이익배당", "배당금 지급 청구권의 소멸시효"],
            [
                "주주명부 및 주식 관련 절차",
                "명의개서 관련 사항",
                "사채권 전자등록",
                "주식의 전자등록",
                "전자주주명부의 작성",
            ],
            [
                "의결권 불통일 행사",
                "소집권자",
                "의결권 행사에 관한 사항",
                "총회의 회의록(의사록)",
                "주주총회의 소집지",
                "주주의 의결권",
                "의결권의 대리행사",
                "상호주에 대한 의결권 제한",
                "주주총회의 결의방법",
                "서면에 의한 주주의 의결권 행사",
                "상장회사의 소수주주에 대한 주주총회 소집의 통지방법",
                "주주총회의 의장에 관한 사항",
                "주주총회의 소집 및 공고",
            ],
            [
                "이사회의 소집 및 운영",
                "사외 이사의 선임",
                "의결권 행사에 관한 사항",
                "이사의 임기",
                "이사의 선임",
                "이사의 책임 및 해임",
                "이사회의 결의 방법 및 요건",
                "이사회의 회의록(의사록)",
                "이사의 감사 보고 의무",
                "이사의 수",
                "이사의 보수와 퇴직금",
            ],
        ]

        def extract_article_numbers(text):
            # 입력값이 문자열인지 확인하고, 아니면 빈 리스트 반환
            if isinstance(text, str):
                return re.findall(r"제\d+조(?:의\d*)?", text)
            return []

        def find_matching_index(df, title):
            if isinstance(title, list) and title:
                title = title[0].strip()
            elif isinstance(title, str):
                title = title.strip()
            else:
                return None

            for idx, row in df.iterrows():
                input_title = extract_article_numbers(row["입력 정관"])
                if input_title and input_title[0].strip() == title:
                    return idx
            return None

        df["수정 및 권고사항"] = ""
        df["총평 2"] = ""
        df["최종 적법 여부"] = ""
        # 각 카테고리별로 리스트를 생성하고 함수를 호출하고, 결과를 바로 처리
        for i, stock_category_list in enumerate(category_lists):
            sen = ""
            for idx, category in enumerate(df["카테고리"]):
                tmp = category.split("#")
                tmp = tmp[:1]

                if set(tmp) <= set(stock_category_list):
                    sen += f"정관 조항 : {df['입력 정관'][idx]}\n변호사 조언 : {df['총평'][idx]}\n\n"

            if sen.strip():
                res = self.law_llm.generate_relative_advice_1(sen, "", "")
                print(res)

                if isinstance(res.get("수정 필요 정관"), list):
                    # 리스트 형태인 경우 처리
                    for item in res["수정 필요 정관"]:
                        if "수정 및 권고사항의 간략한 이유" not in item:
                            pass
                        else:
                            수정_정관_제목 = item[
                                "변호사 조언에 수정이 필요한 정관 조항의 제목"
                            ]
                            참고_정관_제목 = (
                                item.get("참고해야 하는 정관 조항의 제목")
                                or item.get("참고해야 하는 정관 조항")
                                or item.get("참고해야 하는 정관")
                            )
                            수정_이유 = item["수정 및 권고사항의 간략한 이유"]

                            수정_정관_제목 = extract_article_numbers(수정_정관_제목)
                            수정_정관_제목 = 수정_정관_제목[0]
                            참고_정관_제목 = extract_article_numbers(참고_정관_제목)
                            참고_정관_제목 = 참고_정관_제목[0]

                            df.at[수정_정관_row, "수정 및 권고사항"] = 수정_이유

                            if 수정_정관_row is not None and 참고_정관_row is not None:
                                jg = (
                                    df.at[수정_정관_row, "입력 정관"]
                                    + "\n"
                                    + df.at[수정_정관_row, "총평"]
                                )
                                jg_2 = (
                                    df.at[참고_정관_row, "입력 정관"]
                                    + "\n"
                                    + df.at[참고_정관_row, "총평"]
                                )

                                result = self.law_llm.generate_final_advice(
                                    jg=jg, jg_2=jg_2, revision=수정_이유
                                )

                                print(result)
                                if isinstance(result, dict) and "총평 2" in result:
                                    df.at[수정_정관_row, "총평"] = result["총평 2"]
                                    df.at[수정_정관_row, "적법 여부"] = result[
                                        "최종 적법 여부"
                                    ]
                            else:
                                print(
                                    f"수정 또는 참고 정관을 찾을 수 없습니다: {수정_정관_제목}, {참고_정관_제목}"
                                )

                elif isinstance(res.get("수정 필요 정관"), str):
                    # 단일 딕셔너리 형태인 경우 처리
                    if "수정 및 권고사항의 간략한 이유" not in res:
                        pass
                    else:
                        수정_정관_제목 = res["수정 필요 정관"]
                        참고_정관_제목 = (
                            res.get("참고해야 하는 정관 조항의 제목")
                            or res.get("참고해야 하는 정관 조항")
                            or res.get("참고해야 하는 정관")
                        )
                        수정_이유 = res["수정 및 권고사항의 간략한 이유"]
                        print(수정_정관_제목)

                        수정_정관_제목 = extract_article_numbers(수정_정관_제목)
                        참고_정관_제목 = extract_article_numbers(참고_정관_제목)

                        수정_정관_row = find_matching_index(df, 수정_정관_제목)
                        참고_정관_row = find_matching_index(df, 참고_정관_제목)

                        df.at[수정_정관_row, "수정 및 권고사항"] = 수정_이유

                        if 수정_정관_row is not None and 참고_정관_row is not None:
                            jg = (
                                df.at[수정_정관_row, "입력 정관"]
                                + "\n"
                                + df.at[수정_정관_row, "총평"]
                            )
                            jg_2 = (
                                df.at[참고_정관_row, "입력 정관"]
                                + "\n"
                                + df.at[참고_정관_row, "총평"]
                            )

                            result = self.law_llm.generate_final_advice(
                                jg=jg, jg_2=jg_2, revision=수정_이유
                            )

                            print(result)
                            if isinstance(result, dict) and "총평 2" in result:
                                df.at[수정_정관_row, "총평"] = result["총평 2"]
                                df.at[수정_정관_row, "적법 여부"] = result[
                                    "최종 적법 여부"
                                ]

                            else:
                                print(
                                    f"수정 또는 참고 정관을 찾을 수 없습니다: {수정_정관_제목}, {참고_정관_제목}"
                                )

        df = df.drop(columns=["최종 적법 여부"])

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

        for idx, categories in enumerate(result_category_list):
            for cate in categories.split("#"):
                if cate in abs_cate_list:
                    abs_jo += "#" + self.jo_text_list[idx] + "\n"

        abs_result = self.law_llm.generate_absolute_advice(abs_jo)
        save_to_json(abs_result, self.abs_file)

        return df, abs_result

    def display_results(self, selected_index):
        idx = int(selected_index)

        jo_text = self.data_cache[0][idx]  # 정관 내용
        law_text = self.data_cache[1][idx]  # 상법
        law_text_2 = self.data_cache[2][idx]  # 상법시행령
        advice_text = str(self.data_cache[7][idx])  # 총평
        jus = self.data_cache[9][idx]  # 적법 여부

        return (jo_text, law_text, law_text_2, advice_text, self.abs_result, jus)
