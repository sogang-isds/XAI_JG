import openai
import pandas as pd
import json
import numpy as np
import re
from codes.llm import generate_paragraph_vectors

openai.api_key = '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'
input = """
* Example Articles : {articles}
* Category : {cate}
* Subcategory : {sub}
* Detail : {detail}
* Related Commercial law : {law}
"""
input_2 = """
* Example Articles : {articles}
* Category : {cate}
* Subcategory : {sub}
* Related Commercial law : {law}
"""
sys = """#CONTEXT#
I am a legal expert assisting with the drafting of Articles of Incorporation for Korean companies. In terms of company operations, clear and substantial Articles of Incorporation are essential. They serve as the core document defining the basic rules and operational methods of a company, and must meet both the legal requirements of Korea and the company's internal objectives.
########

#OBJECTIVE#
I need to draft provisions of the Articles of Incorporation that reflect the categories, subcategories, details, and related commercial laws provided by the user. This process includes accurately reflecting the key content of the applicable commercial laws and drafting the related provisions of the Articles. The goal is to provide clear and legally valid provisions of the Articles in Korean for each question or checklist item.
I need to check the #input example# and #output example# provided by the user and generate Articles of Incorporation provisions based on similar rules.

########

#STYLE#
The drafting of provisions is conducted in professional Korean. It is preferable to include a significant amount of complex legal terminology in the drafted provision, and the response should consist of only one provision that could realistically exist in a company's Articles of Incorporation, without any specific examples.

#########

#TONE#
The tone should be exactly as it would appear in a provision of the Articles of Incorporation written by an expert. It must be written in Korean.

########

#AUDIENCE#
The intended audience for this provision of the Articles of Incorporation includes corporate executives, management teams, and corporate legal advisors - essentially, anyone involved in drafting or amending a company's Articles of Incorporation. They aim to understand the operational structure and legal requirements of the company and wish to establish clear and effective Articles.

#########

#RESPONSE FORMAT#
This guide is structured as follows:

1. Start with "(the title of the provision of the Articles of Incorporation which you are going to write. It must to include three or two words):"
2. You must write only one provision related to the following question. And you have to response without Line breaks.
#########"""


def generate_gpt(model, input_text):
    """
    어떤 prompt가 들어오든, GPT 모델을 활용하여 답변을 생성하는 함수

    input:
        model: GPT 모델(gpt-4o, gpt-4o-mini 등)
        input_text: 사용자 입력 문장

    output:
        res: 생성된 답변
    """
    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": input_text},
    ]
    response = openai.chat.completions.create(
        model=model, messages=messages, temperature=0.5
    )
    res = response.choices[0].message.content
    return res


def get_embedding(text):
    response = openai.Embedding.create(
        input=text,
        model="text-embedding-3-large",  # 또는 다른 임베딩 모델을 선택할 수 있습니다.
    )
    # response의 data에 1*1536 크기로 작성된 임베딩이 존재함.
    return response["data"]


def check_jo(list_jo, input_jo):
    flag = False
    for i in list_jo:
        tmp_jo = list_jo[i]
        check = tmp_jo.split("(")[0]
        if input_jo in check:
            flag = True
            return i

    if flag == False:
        return flag


def main(input_기재사항_path, version):
    model = "gpt-4o"
    with open(input_기재사항_path) as f:
        data = json.load(f)

    with open("./data/sb_name_index.json") as f:
        mapper = json.load(f)

    with open("./data/sangbub_jo_prompt.json") as f:
        sb = json.load(f)

    with open("./data/standard_large_list_jo.json") as fd:
        standard_jg = json.load(fd)
        abs_jo_indexs = [0, 1, 2, 3, 5, 6, 7, 53]
        abs_jo = []
        for idx in abs_jo_indexs:
            abs_jo.append(standard_jg[str(idx)])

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

    base_dict = {k: v for k, v in zip(abs_cate_list, abs_jo)}

    top_cate_lst = ["절대적 기재사항" for i in range(8)]
    subcategory = list(base_dict.keys())
    details = []
    response_list = list(base_dict.values())
    emb_vectors = []

    for top_cate in data.keys():
        if top_cate == "상대적 기재사항":
            for sub in data[top_cate].keys():
                for key2, sb_nums in data[top_cate][sub].items():

                    each_sb_num = sb_nums.split(",")
                    for sb_tmp in each_sb_num:
                        sb_mapped = (
                            "#" + sb[int(mapper[sb_tmp.strip()])] + "\n\n#######\n\n"
                        )

                        jg = """【주주총회 소집 및 결의】\n1. 주주총회의 소집은 이사회가 결정하며, 정기총회는 매년 1회 일정한 시기에 소집하여야 한다.\n2. 주주총회를 소집할 때에는 주주총회일의 2주 전에 각 주주에게 서면으로 통지를 발송하거나 각 주주의 동의를 받아 전자문서로 통지를 발송하여야 한다.\n3. 자본금 총액이 10억원 미만인 회사는 주주총회일의 10일 전에 각 주주에게 서면으로 통지를 발송하거나 각 주주의 동의를 받아 전자문서로 통지를 발송할 수 있다.\n4. 자본금 총액이 10억원 미만인 회사는 주주 전원의 동의가 있을 경우 소집절차 없이 주주총회를 개최할 수 있으며, 서면에 의한 결의로써 주주총회의 결의를 갈음할 수 있다.\n5. 주주총회는 본 법 또는 정관에 정하는 사항에 한하여 결의할 수 있다.
* Category : 주주총회에 관한 사항
* Subcategory : 주주총회의 소집통지 및 결의"""

                        tmp_input = input.format(
                            articles=jg,
                            cate="정관의 " + top_cate,
                            sub=sub,
                            detail=key2,
                            law=sb_mapped,
                        )
                        res = generate_gpt(model, tmp_input)

                        response_list.append(res)
                        top_cate_lst.append(sub)
                        subcategory.append(key2)

        elif top_cate == "임의적 기재사항":
            for key2, sb_nums in data[top_cate].items():
                each_sb_num = sb_nums.split(",")
                for sb_tmp in each_sb_num:
                    sb_mapped = (
                        "#" + sb[int(mapper[sb_tmp.strip()])] + "\n\n#######\n\n"
                    )

                    jg = """【주주총회 소집 및 결의】\n1. 주주총회의 소집은 이사회가 결정하며, 정기총회는 매년 1회 일정한 시기에 소집하여야 한다.\n2. 주주총회를 소집할 때에는 주주총회일의 2주 전에 각 주주에게 서면으로 통지를 발송하거나 각 주주의 동의를 받아 전자문서로 통지를 발송하여야 한다.\n3. 자본금 총액이 10억원 미만인 회사는 주주총회일의 10일 전에 각 주주에게 서면으로 통지를 발송하거나 각 주주의 동의를 받아 전자문서로 통지를 발송할 수 있다.\n4. 자본금 총액이 10억원 미만인 회사는 주주 전원의 동의가 있을 경우 소집절차 없이 주주총회를 개최할 수 있으며, 서면에 의한 결의로써 주주총회의 결의를 갈음할 수 있다.\n5. 주주총회는 본 법 또는 정관에 정하는 사항에 한하여 결의할 수 있다.
* Category : 주주총회에 관한 사항
* Subcategory : 주주총회의 소집통지 및 결의"""

                    tmp_input = input_2.format(
                        articles=jg, cate="정관의 " + top_cate, sub=key2, law=sb_mapped
                    )
                    res = generate_gpt(model, tmp_input)

                    response_list.append(res)
                    top_cate_lst.append(top_cate)
                    subcategory.append(key2)

    df = pd.DataFrame(
        {
            "Subcategory": top_cate_lst,
            "Details": subcategory,
            "generated 조항": response_list,
        }
    )

    df.to_csv(f"./data/category_to_jo_result_{version}.csv", index=False)

    generate_paragraph_vectors(
        df["generated 조항"].to_list(),
        f"./data/category_to_jo_result_embedding_{version}.pkl",
    )


if __name__ == "__main__":
    main("/home/lightwsrld/legal/data/기재사항_final.json", "0830")
