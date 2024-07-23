import json
import re
import os
import pandas as pd
import openai
from .jb_import_file import *
from .jb_use_files import *

class RELLegalAdvisor:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.data_cache = {}
        os.makedirs(self.cache_dir, exist_ok=True)

    def res_advice(self, df):
        results = []
        for index, row in df.iterrows():
            prompt = f"""#Category#
{row['Category']}

#사용자 정관 조항#
{row['정관']}

#관련 상법#
{row['상법']}

다음은 #사용자 정관 조항#과 그 분류, 그리고 분류에 따른 #관련 상법#이다. 너는 한국 법률 전문가로서 주어진 정관이 적절하게 작성되었는지 여부를 #관련 상법#과 비교하여 검토하여야 한다. 
만약 #관련 상법#이 나타나지 않는다면 #사용자 정관 조항#이 준용하는 다른 정관이 있는지 확인하고, 있다면 해당 정관 조항을 확인하라고 조언하라. 없다면 #관련 상법#이 없다고 답하라.
또한, #관련 상법#의 내용이 실질적으로 #사용자 정관 조항#과 관련이 없다고 판단이 될 경우, '관련 상법 재 검색 필요' 라는 문구를 출력하고, #관련 상법# 내용을 무시하고 #사용자 정관 조항#에 대한 검토를 진행하라.
주어진 #사용자 정관 조항#을 검토하고 정관의 적법성에 대해서 답변하여라.
"""
            res = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}]
            )
            results.append(res.choices[0].message["content"])

        df['변호사 조언'] = results
        return df

    def process_data(self, current_id, standard_jg_list, rewritting_query, jg_category):
        with open(f"./data/company/{current_id}_list_jo.json", "r") as f:
            input_jg = json.load(f)

        pattern = r'\s*제\d+조(?:의\d+)?\s*\('
        filter_input_jg = []

        standard_idx_list = [0, 1, 2, 3, 5, 6, 7, 53]
        corpus = [standard_jg_list[str(i)] for i in standard_idx_list]
        corpus += list(rewritting_query['generated 조항'])

        for i in range(len(input_jg)):
            filter_input_jg.append(re.sub(pattern, '', input_jg[str(i)])) 

        paragraph_vectors = open_vector(f"./data/company/{current_id}_paragrph_embedding.txt")
        doc_vectors = open_vector("./data/embedding_category_rewriting_include_sb_all_gpt_0715.txt")

        search_index_list = getting_bm25_with_cosine_sim(corpus, filter_input_jg, paragraph_vectors, doc_vectors)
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
            tmp_result = generate_label('gpt-4o', i, category_list[idx], jg_category)
            result_json = json.loads(tmp_result)
            res_list.append(result_json['category'])

        first_result = pd.DataFrame({
            '정관': list_jo,
            'Category': res_list
        })

        return first_result

    def cache_data(self, selected_id):
        input_jg, jg_sb_dict, ref_sb, idx_sb_dict, standard_jg_list, jg_category, rewritting_query = DataCache.load_data(selected_id)
        cache_file = os.path.join(self.cache_dir, f"{selected_id}_res_cache.csv")

        if os.path.exists(cache_file):
            df = pd.read_csv(cache_file)
            self.data_cache[selected_id] = (df['정관'], df['상법'], df['변호사 조언'])
            return [str(i) for i in df.index], "데이터가 성공적으로 캐싱되었습니다."

        first_result = self.process_data(selected_id, standard_jg_list, rewritting_query, jg_category)

        cate_list = ['회사의 상호 및 명칭', '회사의 목적', '회사의 소재지', '회사의 공고방법', '회사가 발행할 주식의 총수', '회사가 액면주식을 발행하는 경우 1주의 금액', '회사의 설립시에 발행하는 주식의 총수', '발기인의 성명, 주소, 주민등록번호']
        standard_list = []
        full_list = [i for i in range(len(first_result))]

        for idx, i in enumerate(first_result['Category']):
            categories = i.split('#')
            for category in categories:
                if category in cate_list:
                    standard_list.append(idx)
        
        corpus = rewritting_query['generated 조항']
        query_list = []

        for i in range(len(first_result)):
            if i in standard_list:
                continue
            query_list.append(first_result['정관'][i])

        total_paragraph_vector = open_vector(f"./data/company/{selected_id}_paragrph_embedding.txt")
        doc_vectors = open_vector("./data/embedding_category_rewriting_include_sb_all_gpt_0715.txt")[8:]
        use_list = list(set(full_list) - set(standard_list))
        paragraph_vectors = total_paragraph_vector[use_list]

        search_index_list = getting_bm25_with_cosine_sim(corpus, query_list, paragraph_vectors, doc_vectors)
        result_list = [[], [], [], [], []]

        for tmp_list in search_index_list:
            for i in range(5):
                result_list[i].append(rewritting_query['generated 조항'][tmp_list[i]])

        category_list = []
        for i in range(len(result_list[0])):
            tmp_idx_list = [result_list[j][i] for j in range(5)]
            category_list.append(tmp_idx_list)

        res_list = []
        tmp_list_jo = [first_result['정관'][i] for i in range(len(first_result)) if i not in standard_list]

        for idx, i in enumerate(tmp_list_jo):
            tmp_result = generate_label_2('gpt-4o', i, category_list[idx], jg_category)
            result_json = json.loads(tmp_result)
            res_list.append(result_json['category'])

        res_df = pd.DataFrame({
            '정관': tmp_list_jo,
            'Category': res_list
        })

        res_df['상법'] = res_df['Category'].apply(lambda x: get_jg_value(x, jg_sb_dict))

        ref_sb_dict = {}
        for line in ref_sb:
            match = re.match(r'(제\d+조의?\d*)', line)
            if match:
                ref_sb_dict[match.group(1)] = line

        res_df['상법'] = res_df['상법'].apply(lambda x: replace_jg_value(x, ref_sb_dict))
        final_df = self.res_advice(res_df)

        final_df.to_csv(cache_file, index=False)
        self.data_cache[selected_id] = (final_df['정관'], final_df['상법'], final_df['변호사 조언'])
        return [str(i) for i in final_df.index], "데이터가 성공적으로 캐싱되었습니다."

    def display_results(self, selected_id, selected_index):
        if selected_id not in self.data_cache:
            raise ValueError("Data not found. Please cache the data first.")
        idx = int(selected_index)
        return self.data_cache[selected_id][0][idx], self.data_cache[selected_id][1][idx], self.data_cache[selected_id][2][idx]