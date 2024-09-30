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
        for jo in self.jo_text_list:
            if "준용" in jo:
                self.rewritting_results.append(self.rewritting_junyong(jo))
                self.junyong_bool.append(True)
            else:
                self.rewritting_results.append(jo)
                self.junyong_bool.append(False)
            

        # 조 이름의 앞부분이 번호 제거된 텍스트 리스트
        self.filtered_jo_text_list = filter_jo_text(self.rewritting_results)
        

        

        self.doc_vectors = np.array(pickle.load(open("./data/category_to_jo_result_embedding_0830.pkl", "rb")))


        if os.path.exists(self.cache_file):
            df = pd.read_csv(self.cache_file)
            self.data_cache = (
                df["입력 정관"],
                df["관련 상법"],
                df["적법성"],
                df["정관과 법령의 비교"],
                df["관련법령 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
            )
            self.abs_result = load_json(self.abs_file)

        else:
            df, abs_result = self.generate_advice()
            self.data_cache = (
                df["입력 정관"],
                df["관련 상법"],
                df["적법성"],
                df["정관과 법령의 비교"],
                df["관련법령 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
            )
            df.to_csv(self.cache_file, index=False)
            self.abs_result = abs_result

    def get_jo_indices(self):
        return [str(i) for i in self.data_cache[0].index]
    
    def rewritting_junyong(self, jo):

        pattern = r"제\d{1,2}조(?=의 규정)"
        match = re.search(pattern, jo)
        if match:
            junyong_jo_number = match.group()
        else:
            junyong_jo_number = "없음"

        junyong_target = ""

        for original_jg in self.jo_text_list:
            if original_jg.startswith(junyong_jo_number):
                junyong_target += original_jg + "\n\n"

        rewritting_result = self.law_llm.rewrite_junyong(jo, junyong_target)
        rewritting_result = rewritting_result["재작성 조항"]

        return rewritting_result
        
    def generate_advice(self):
        (jg_sb_dict, ref_sb, rewritten_jg, sb_law) = DataLoader.load_data()

        corpus = rewritten_jg['generated 조항'].to_list()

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
        extra = []
        result_advice1 = []
        result_advice2 = []
        result_advice3 = []
        result_advice4 = []
        result_advice5 = []
        result_advice6 = []
        
        # '관련 조항 없음'인 값들만 저장 
        no_related = []
        
        for idx, (jo_text, category_list) in enumerate(
            zip(self.filtered_jo_text_list, searched_results)
        ):
            category_text = generate_category_text(rewritten_jg, category_list)
            category_result = self.law_llm.generate_category_label(jo_text, category_text)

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
            
            ext = ""
            ## 상법, 상법시행령이 '관련 조항 없음'인 경우만 추출
            if sb == '관련 조항 없음' or sb_content =='관련 조항 없음':
                no_related = [{
                    "입력 정관": jo_text,
                    "관련 법령": sb,
                    "관련 시행령": sb_content
                }]
                print("no_related 리스트:", no_related)

                lang_no = pd.DataFrame(no_related)
                lang_no['조항 이름'] = lang_no['입력 정관'].apply(lambda x: re.search(r'[\(\[](.*?)[\)\]]', x).group(1) if re.search(r'[\(\[](.*?)[\)\]]', x) else "")
                lang_df = LangGraph(lang_no)
                result = lang_df.process_no_related()
                print("lang_no 데이터프레임:", result) 
                
                jo_text = result['입력 정관']
                sb = result['관련 상법']
                sb_content = result['관련 상법시행령']
                ext = result['타 법령']
                print("ext 값:", ext)
                extra.append(ext)
            
            else:
                ext = '\n'
                extra.append(ext)

            rel_result = self.law_llm.generate_relative_advice(jo_text, sb, sb_content, ext)

            result_advice1.append(rel_result["적법성"])
            result_advice2.append(rel_result["정관과 법령의 비교"])
            result_advice3.append(rel_result["관련법령 존재 유무"])
            result_advice4.append(rel_result["타 정관 조항"])
            result_advice5.append(rel_result["총평"])
            result_advice6.append(rel_result['적법 여부'])

        df = pd.DataFrame()
        df["입력 정관"] = self.jo_text_list
        df['준용 재작성 결과'] = self.rewritting_results
        df['준용 여부'] = self.junyong_bool
        df["카테고리"] = result_category_list
        df["관련 상법"] = sb_list
        df["관련 상법시행령"] = sb_content_list
        df["타 법령"] = extra
        df["적법성"] = result_advice1
        df["정관과 법령의 비교"] = result_advice2
        df["관련법령 존재 유무"] = result_advice3
        df["타 정관 조항"] = result_advice4
        df["총평"] = result_advice5
        df['적법 여부'] = result_advice6

        result_path = os.path.join(self.cache_dir, "final_result.csv")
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
        advice_text = (
            str(self.data_cache[2][idx])  # 적법성
            + "\n"
            + str(self.data_cache[3][idx])  # 정관과 상법의 비교
            + "\n"
            + str(self.data_cache[5][idx])  # 타 정관 조항
            + "\n"
            + str(self.data_cache[6][idx])  # 총평
        )

        return (
            jo_text,
            law_text,
            advice_text,
            self.abs_result,
        )
