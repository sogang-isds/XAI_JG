import json
import pickle
import re
import os
import pandas as pd
import openai

from codes.llm import get_embeddings
from utils.utils import load_json
from .jb_import_file import *
from .jb_use_files import *


class RELLegalAdvisor:
    def __init__(self, input_file, cache_dir="tmp"):
        self.cache_dir = cache_dir

        filename = os.path.basename(input_file)
        cache_dir = os.path.join(self.cache_dir, filename)
        os.makedirs(cache_dir, exist_ok=True)

        self.cache_file = os.path.join(cache_dir, f"rel_cache.csv")
        self.vector_file = os.path.join(cache_dir, "paragraph_embedding.pkl")
        self.abs_file = os.path.join(cache_dir, "abs_result.txt")

        self.input_jg = load_json(input_file)

        self.paragraph_vectors = self.generate_paragraph_vectors()

        if os.path.exists(self.cache_file):
            df = pd.read_csv(self.cache_file)
            self.data_cache = (
                df["정관"],
                df["상법"],
                df["적법성"],
                df["정관과 상법의 비교"],
                df["관련상법 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
            )
            with open(self.abs_file, "r") as f:
                self.abs_result = f.read()
            # return [str(i) for i in df.index], "데이터가 성공적으로 캐싱되었습니다."
        else:
            df, standard_list = self.generate_advice()
            self.data_cache = (
                df["정관"],
                df["상법"],
                df["적법성"],
                df["정관과 상법의 비교"],
                df["관련상법 존재 유무"],
                df["타 정관 조항"],
                df["총평"],
            )
            df.to_csv(self.cache_file, index=False)

            abs_input_jgs = ""
            for idx, row in df.iterrows():
                if idx in standard_list:
                    abs_input_jgs += f"index: {idx}\n정관 조항: {row['정관']}\n"

            self.abs_result = self.ad_advice(abs_input_jgs)
            with open(self.abs_file, "w") as f:
                f.write(self.abs_result)

    def get_jo_indices(self):
        return [str(i) for i in self.data_cache[0].index]

    def generate_paragraph_vectors(self):
        if os.path.exists(self.vector_file):
            paragraph_vectors = pickle.load(open(self.vector_file, "rb"))
            return np.array(paragraph_vectors)

        text_list = list(self.input_jg.values())
        paragraph_vectors = get_embeddings(text_list)
        # print(paragraph_vectors)

        # save
        pickle.dump(paragraph_vectors, open(self.vector_file, "wb"))

        return np.array(paragraph_vectors)

    def res_advice(self, df):
        results = []
        for index, row in df.iterrows():
            prompt = f"""#사용자 정관 조항#
{row['정관']}

#관련 상법#
{row['상법']}
{row['상법시행령']}

#RESPONSE FORMAT#
{{"적법성" : "",
"정관과 상법의 비교": "",
"관련상법 존재 유무" : "",
"타 정관 조항" : "",
"총평" : ""
}}
######
다음은 #사용자 정관 조항#과 그 분류, 분류에 따른 #관련 상법#이다. 너는 한국 법률 전문가로서 주어진 정관이 적절하게 작성되었는지 여부를 #관련 상법#과 비교하여 검토하여야 한다.
#관련 상법#이 있는지 없는지 확인하라. #관련 상법#이 "관련 조항 없음" 으로 나타난 경우, "정관과 상법의 비교" 란에 "검색된 상법 없음" 으로 적어라. 그렇지 않다면 #사용자 정관 조항#에서 언급하는 것이 해당되는 모든 #관련 상법#의 조항과 비교하여 적법성을 면밀히 판단하라. 법령이 규정한 내용을 확대 해석한 정관 조항은 법령 위반 소지사항이 우려되므로 수정을 제안하라. 적법하다고 판단하였더라도, 법에서 규정한 숫자나 값을 위배하지는 않았는지 #관련 상법#의 다른 부분을 확인하고 다시 한 번 검토하여 확실한 것만 "적법성"에 상세히 이유를 적어라. (예를 들어, "~의 2분의 1 범위 내에서" 라는 말은 "~의 4분의 1 범위 내에서" 라는 범위를 초과하는 것으로, 법령 위반 소지가 우려된다.) #사용자 정관 조항#이 여러 항으로 구분되어 있다 하더라도, 전체를 고려하며 한번에 모든 조언을 생성하라.
"정관과 상법의 비교"에는 #관련 상법#의 어떤 부분이 #사용자 정관 조항#의 적법성을 판단하는데 사용되었는지만 간략하게 적고, "관련상법 존재 유무"는 "True"로 답하라. 만약 실질적으로 #관련 상법#의 내용이 #사용자 정관 조항#의 적법성을 판단하는데 관련이 없는 경우, 그 이유를 "정관과 상법의 비교"에 적고, "관련상법 존재 유무"는 "False"로 답하라.
만약 #사용자 정관 조항#에서 언급하고 있는 다른 정관 조항이 있다면 "타 정관 조항"에 해당 조항 번호(예: 제25조,제11조의2)를 '조' 단위까지만 기입하라. 언급하는 정관 조항의 갯수가 여러 개일 경우, #로 구분하여 답하라. 없다면 "타 정관 조항"에 "없음"이라고 답하라.
연관된 상법이 없으면 없기 때문에 평가할 수 없다고 총평을 작성하고, 수정사항이 있다면 수정사항에 집중하여 총평을 작성하라.
위의 요구사항을 모두 만족하는 JSON 형식으로 #RESPONSE FORMAT#에 맞게 답하라."""
            res = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )

            results.append(res.choices[0].message.content)

        (
            df["적법성"],
            df["정관과 상법의 비교"],
            df["관련상법 존재 유무"],
            df["타 정관 조항"],
            df["총평"],
        ) = self.formatting_response(results)

        return df

    def formatting_response(self, results):
        final_res = []
        for res in results:
            try:
                res = res.replace("```json", "").replace("```", "")
                res = json.loads(res)
                final_res.append(
                    [
                        res["적법성"],
                        res["정관과 상법의 비교"],
                        res["관련상법 존재 유무"],
                        res["타 정관 조항"],
                        res["총평"],
                    ]
                )
            except:
                final_res.append(["", "", "", "", ""])

        return zip(*final_res)

    def process_data(self, input_jg, standard_jg_list, rewritting_query, jg_category):
        filter_input_jg = []
        pattern = r"\s*제\d+조(?:의\d+)?\s*\("
        standard_idx_list = [0, 1, 2, 3, 5, 6, 7, 53]
        # corpus = [standard_jg_list[str(i)] for i in standard_idx_list]
        corpus = list(jg_category.keys())

        for i in range(len(input_jg)):
            filter_input_jg.append(re.sub(pattern, "", input_jg[str(i)]))

        doc_vectors = open_vector(
            os.path.join(
                APP_ROOT,
                "data/embedding_category_rewriting_include_sb_all_gpt_0802.txt",
            )
        )
        # print(doc_vectors.shape)

        search_index_list = getting_bm25_with_cosine_sim(
            corpus, filter_input_jg, self.paragraph_vectors, doc_vectors
        )
        result_list = [[], [], [], [], []]

        for tmp_list in search_index_list:
            for i in range(5):
                result_list[i].append(corpus[tmp_list[i]])

        category_list = []
        for i in range(len(result_list[0])):
            tmp_idx_list = [result_list[j][i] for j in range(5)]
            category_list.append(tmp_idx_list)

        res_list = []
        list_jo = [input_jg[str(i)] for i in input_jg]

        for idx, i in enumerate(list_jo):
            tmp_result = generate_label("gpt-4o", i, category_list[idx], jg_category)
            result_json = json.loads(tmp_result)
            res_list.append(result_json["category"])

        first_result = pd.DataFrame({"정관": list_jo, "Category": res_list})

        return first_result

    def generate_advice(self):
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

        first_result = self.process_data(
            self.input_jg, standard_jg_list, rewritting_query, jg_category
        )

        cate_list = [
            "회사의 상호 및 명칭",
            "회사의 목적",
            "회사의 소재지",
            "회사의 공고방법",
            "회사가 발행할 주식의 총수",
            "회사가 액면주식을 발행하는 경우 1주의 금액",
            "회사의 설립시에 발행하는 주식의 총수",
            "발기인의 성명, 주소, 주민등록번호",
        ]
        standard_list = []
        full_list = [i for i in range(len(first_result))]

        for idx, i in enumerate(first_result["Category"]):
            categories = i.split("#")
            for category in categories:
                if category in cate_list:
                    standard_list.append(idx)

        corpus = list(jg_category.keys())
        query_list = []

        for i in range(len(first_result)):
            # 절대적 기재사항인 경우에도 무관하게 그대로 적용해야 할지? -> 일단 nope.
            # if i in standard_list:
            #     continue
            query_list.append(list(jg_category.keys())[i])

        doc_vectors = open_vector(
            os.path.join(
                APP_ROOT,
                "data/embedding_category_rewriting_include_sb_all_gpt_0802.txt",
            )
        )
        # use_list = list(set(full_list) - set(standard_list))
        paragraph_vectors = self.paragraph_vectors[full_list]

        search_index_list = getting_bm25_with_cosine_sim(
            corpus, query_list, paragraph_vectors, doc_vectors
        )
        result_list = [[], [], [], [], []]

        for tmp_list in search_index_list:
            for i in range(5):
                result_list[i].append(list(jg_category.keys())[tmp_list[i]])

        # category_list = []
        # for i in range(len(result_list[0])):
        #     tmp_idx_list = [result_list[j][i] for j in range(5)]
        #     category_list.append(tmp_idx_list)

        # res_list = []
        # tmp_list_jo = [
        #     first_result["정관"][i]
        #     for i in range(len(first_result))
        #     if i not in standard_list
        # ]

        # for idx, i in enumerate(tmp_list_jo):
        #     tmp_result = generate_label_2("gpt-4o", i, category_list[idx], jg_category)
        #     result_json = json.loads(tmp_result)
        #     res_list.append(result_json["category"])

        # res_df = pd.DataFrame({"정관": tmp_list_jo, "Category": res_list})
        # 위 내용은 중복해서 실행되는 분류기
        res_df = first_result.copy()
        res_df["상법"] = res_df["Category"].apply(lambda x: get_jg_value(x, jg_sb_dict))

        ref_sb_dict = {}
        for line in ref_sb:
            match = re.match(r"(제\d+조의?\d*)", line)
            if match:
                ref_sb_dict[match.group(1)] = line

        res_df["상법"] = res_df["상법"].apply(
            lambda x: replace_jg_value(x, ref_sb_dict)
        )
        res_df["상법시행령"] = res_df["상법"].apply(
            lambda x: find_law_content(
                map_law_to_sb_dict(extract_clause_number(x)), sb_law
            )
        )
        final_df = self.res_advice(res_df)

        return final_df, standard_list

    def ad_advice(self, input_jg):
        prompt = f"""#Category#
[items]:
{input_jg}

다음은 정관의 절대적 기재사항과 관련된 정관조항들이다. 이때 절대적 기재사항과 관련된 상법은 다음과 같다. 

######

[상법] 제289조 (정관의 작성, 절대적 기재사항)①발기인은 정관을 작성하여 다음의 사항을 적고 각 발기인이 기명날인 또는 서명하여야 한다. 
1. 목적 2. 상호 3. 회사가 발행할 주식의 총수 4. 액면주식을 발행하는 경우 1주의 금액 5. 회사의 설립시에 발행하는 주식의 총수 6. 본점의 소재지 7. 회사가 공고를 하는 방법 8. 발기인의 성명·주민등록번호 및 주소 
2. ③ 회사의 공고는 관보 또는 시사에 관한 사항을 게재하는 일간신문에 하여야 한다. 다만, 회사는 그 공고를 정관으로 정하는 바에 따라 전자적 방법으로 할 수 있다. <개정 2009. 5. 28.> 
3. ④ 회사는 제3항에 따라 전자적 방법으로 공고할 경우 대통령령으로 정하는 기간까지 계속 공고하고, 재무제표를 전자적 방법으로 공고할 경우에는 제450조에서 정한 기간까지 계속 공고하여야 한다. 다만, 공고기간 이후에도 누구나 그 내용을 열람할 수 있도록 하여야 한다. <신설 2009. 5. 28.> 
4. ⑤ 회사가 전자적 방법으로 공고를 할 경우에는 게시 기간과 게시 내용에 대하여 증명하여야 한다. <신설 2009. 5. 28.> ⑥ 회사의 전자적 방법으로 하는 공고에 관하여 필요한 사항은 대통령령으로 정한다. 
[항목] 1. 목적 2. 상호 3. 회사가 발행할 주식의 총수 4. 액면주식을 발행하는 경우 1주의 금액 5. 회사의 설립시에 발행하는 주식의 총수 6. 본점의 소재지 7. 회사가 공고를 하는 방법 8. 발기인의 성명·주민등록번호 및 주소 

[상법] 제329조(자본금의 구성)① 회사는 정관으로 정한 경우에는 주식의 전부를 무액면주식으로 발행할 수 있다. 다만, 무액면주식을 발행하는 경우에는 액면주식을 발행할 수 없다.
② 액면주식의 금액은 균일하여야 한다.
③ 액면주식 1주의 금액은 100원 이상으로 하여야 한다.
④ 회사는 정관으로 정하는 바에 따라 발행된 액면주식을 무액면주식으로 전환하거나 무액면주식을 액면주식으로 전환할 수 있다.
⑤ 제4항의 경우에는 제440조, 제441조 본문 및 제442조를 준용한다.
######

위 상법 제289조의 주어진 [항목]들이 모두 적절히 기재되어 있는지 확인하고, 특히 [항목] 4.의 경우 상법 제329조에 기반하여 확인하고, 모두 적절히 작성되어 있는지 그렇지 않은 지에 대해서 답변하시오. 이 때, 발기인의 주민등록번호는 작성하지 않아도 됩니다.
존재하지 않는다면 어느 항목이 존재하지 않는지, 해당 항목에 대해서 어떤 수정사항이 존재하는지 답변하시오.
        """
        res = generate_gpt("gpt-4o", prompt)
        return res

    def display_results(self, selected_index):
        idx = int(selected_index)
        return (
            self.data_cache[0][idx],
            self.data_cache[1][idx],
            str(self.data_cache[2][idx])
            + "\n"
            + str(self.data_cache[3][idx])
            + "\n"
            + str(self.data_cache[5][idx])
            + "\n"
            + str(self.data_cache[6][idx]),
            self.abs_result,
        )
