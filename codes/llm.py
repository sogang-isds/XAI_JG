import inspect
import os
import pickle
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
from openai import OpenAI
import openai

from logger import logger
key = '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'

def get_embedding(text):
    client = OpenAI()
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-large",  # 또는 다른 임베딩 모델을 선택할 수 있습니다.
    )
    return response.data[0].embedding


def get_embeddings(text_list: list):
    client = openai.OpenAI(api_key = key)
    response = client.embeddings.create(
        input=text_list,
        model="text-embedding-3-large",  # 또는 다른 임베딩 모델을 선택할 수 있습니다.
    )

    embeddings = []
    for data in response.data:
        embeddings.append(data.embedding)
    return embeddings


def generate_paragraph_vectors(text_list: list, vector_file: str):
    """Generate paragraph vectors for a list of text

    Args:
        text_list (list): list of text
        vector_file (str): file path to save the paragraph vectors

    Returns:
        np.array: paragraph vectors
    """
    if os.path.exists(vector_file):
        paragraph_vectors = pickle.load(open(vector_file, "rb"))
        return np.array(paragraph_vectors)

    paragraph_vectors = get_embeddings(text_list)

    # save
    directory_path = os.path.dirname(vector_file)
    os.makedirs(directory_path, exist_ok=True)
    pickle.dump(paragraph_vectors, open(vector_file, "wb"))

    return np.array(paragraph_vectors)


def generate_category_text(rewritten_jg, category_list):
    category_text = ""
    for category in category_list:
        category_text += f"* {rewritten_jg[rewritten_jg['generated 조항'] == category]['Details'].item()}\n"
    category_text += "* 관련 조항 없음"
    return category_text


GENERATE_LABEL_PROMPT = """
#OBJECT#
As a lawyer, you are required to determine which #CATEGORY# a given Article of Incorporation (AOI) falls under. The AOI may fall under one or more categories, or it may not fall under any category. However, the AOI can belong to a maximum of two categories. When deciding which category the AOI falls under, focus on the title.

If the AOI does not fall under any category, respond with '관련 조항 없음'. If the AOI falls under multiple categories, mention all applicable categories. When listing multiple categories, use '#' as the separator. Ensure that you use the exact names of the categories when responding. Follow the #RESPONSE FORMAT# for your answers.

The response should be in Korean, where given categories are all in Korean.

#CATEGORY#
{category}
######

[Articles of Incorporations]
{jg}

{format_instructions}
#######
"""

GENERATE_REL_ADVICE_PROMPT = """
#사용자 정관 조항#
{jg}

#관련 상법#
{sb}
{sb_tmp}

#타 법령#
{ext}

######
다음은 #사용자 정관 조항#과 그 분류, 분류에 따른 #관련 법령#이다. 너는 한국 법률 전문가로서 주어진 정관이 적절하게 작성되었는지 여부를 #관련 법령#과 비교하여 검토하여야 한다.
#관련 법령#이 있는지 없는지 확인하라. #관련 법령#은 #관련 상법#을 먼저 보고, 없다면 #타 법령#을 확인하라.
#관련 법령#이 모두 "관련 조항 없음" 으로 나타난 경우, "정관과 법령의 비교" 란에 "검색된 법령 없음" 으로 적어라. 그렇지 않다면 #사용자 정관 조항#에서 언급하는 것에 해당되는 모든 #관련 법령# 조항과 비교하여 적법성을 면밀히 판단하라. 법령이 규정한 내용을 확대 해석한 정관 조항은 법령 위반 소지사항이 우려되므로 수정을 제안하라. 적법하다고 판단하였더라도, 법에서 규정한 숫자나 값을 위배하지는 않았는지 #관련 법령#의 다른 부분을 확인하고 다시 한 번 검토하여 확실한 것만 "적법성"에 상세히 이유를 적어라. #사용자 정관 조항#이 여러 항으로 구분되어 있다 하더라도, 전체를 고려하며 한번에 모든 조언을 생성하라.
"정관과 법령의 비교"에는 #관련 법령#의 어떤 부분이 #사용자 정관 조항#의 적법성을 판단하는데 사용되었는지만 간략하게 적고, "관련법령 존재 유무"는 "True"로 답하라. 만약 실질적으로 #관련 법령#의 내용이 #사용자 정관 조항#의 적법성을 판단하는데 관련이 없는 경우, 그 이유를 "정관과 상법의 비교"에 적고, "관련상법 존재 유무"는 "False"로 답하라.
만약 #사용자 정관 조항#에서 언급하고 있는 다른 정관 조항이 있다면 "타 정관 조항"에 해당 조항 번호(예: 제25조,제11조의2)를 '조' 단위까지만 기입하라. 언급하는 정관 조항의 갯수가 여러 개일 경우, #로 구분하여 답하라. 없다면 "타 정관 조항"에 "없음"이라고 답하라.
연관된 법령이 없으면 없기 때문에 평가할 수 없다고 총평을 작성하고, 수정사항이 있다면 수정사항에 집중하여 총평을 작성하라.
최종적으로 총평을 확인하고 "적법 여부"에 주어진 정관이 적법할 경우 "적법", 적법하지 않을 경우 "부적법", 법에 저촉되진 않으나 변호사의 확인이 필요하다고 판단할 경우 "확인 필요"라고 답학라.
위의 요구사항을 모두 만족하는 JSON 형식으로 #RESPONSE FORMAT#에 맞게 답하라.

{format_instructions}
"""

GENERATE_ABS_ADVICE_PROMPT = """
[items]:
{jg}

다음은 정관의 절대적 기재사항과 관련된 정관조항들이다. 이때 절대적 기재사항과 관련된 상법은 다음과 같다. 

######

[상법] 제289조 (정관의 작성, 절대적 기재사항)①발기인은 정관을 작성하여 다음의 사항을 적고 각 발기인이 기명날인 또는 서명하여야 한다. 
1. 목적 2. 상호 3. 회사가 발행할 주식의 총수 4. 액면주식을 발행하는 경우 1주의 금액 5. 회사의 설립시에 발행하는 주식의 총수 6. 본점의 소재지 7. 회사가 공고를 하는 방법 8. 발기인의 성명·주민등록번호 및 주소 
2. ③ 회사의 공고는 관보 또는 시사에 관한 사항을 게재하는 일간신문에 하여야 한다. 다만, 회사는 그 공고를 정관으로 정하는 바에 따라 전자적 방법으로 할 수 있다. <개정 2009. 5. 28.> 
3. ④ 회사는 제3항에 따라 전자적 방법으로 공고할 경우 대통령령으로 정하는 기간까지 계속 공고하고, 재무제표를 전자적 방법으로 공고할 경우에는 제450조에서 정한 기간까지 계속 공고하여야 한다. 다만, 공고기간 이후에도 누구나 그 내용을 열람할 수 있도록 하여야 한다. <신설 2009. 5. 28.> 
4. ⑤ 회사가 전자적 방법으로 공고를 할 경우에는 게시 기간과 게시 내용에 대하여 증명하여야 한다. <신설 2009. 5. 28.> ⑥ 회사의 전자적 방법으로 하는 공고에 관하여 필요한 사항은 대통령령으로 정한다. 
[항목] 1. 목적 2. 상호 3. 회사가 발행할 주식의 총수 4. 액면주식을 발행하는 경우 1주의 금액 5. 회사의 설립시에 발행하는 주식의 총수 6. 본점의 소재지 7. 회사가 공고를 하는 방법 8. 발기인의 성명·주민등록번호 및 주소 

######

위 상법 제289조의 1항에 해당하는 내용들이 모두 기재 되어있는지 여부 및 각 항목에 해당하는 [item]을 요약하여 출력하시오. 이 때, 발기인의 주민등록번호는 작성하지 않아도 됩니다.
최종 적법여부에서는 어느 항목이 존재하지 않는지 확인하고 상법 제289조에 따라 추가해야할 조항이 있다면 해당 조항의 예시를 안내하시오.

{format_instructions}
"""

REWRITE_JUNYONG_PROMPT = """
#instruction#
"준용규정"이란 특정 조문을 그와 성질이 유사한 규율 대상에 대해 그 성질에 따라 다소 수정하여 적용하는 것을 의미한다.
#수정 대상 조항#을 "준용한다"라는 말을 사용하지 않고 #준용 대상 조항#을 참고하여 명확히 서술하라.
이는 수정 대상 조항을 다시 작성하는 것으로, 수정 대상 조항의 번호, 제목, 형식은 유지하라.

#수정 대상 조항#
{jg_original}

#준용 대상 조항#
{jg_junyong}

#####
{format_instructions}
"""


class LawAdvisorLLM:
    def __init__(self, model_name):
        self.llm = ChatOpenAI(model=model_name, temperature=0.5)
        self.llm_pred_cate = ChatOpenAI(model=model_name, temperature=0.15)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    def generate_category_label(self, jo_text, category_text):
        """
        카테고리 후보 목록에서 조항과 관련된 카테고리 1개를 선택
        """
        # 로깅을 위한 정보
        current_class_name = self.__class__.__name__
        current_method_name = inspect.currentframe().f_code.co_name

        response_schemas = [
            ResponseSchema(
                name="answer", description="The answer to the user's question."
            )
        ]
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_template(
            GENERATE_LABEL_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        )

        chain = prompt | self.llm_pred_cate | output_parser

        chain = chain.with_config(
            {
                "run_name": inspect.currentframe().f_code.co_name,
                "tags": [self.llm_pred_cate.model_name],
            }
        )

        result = chain.invoke({"category": category_text, "jg": jo_text})
        logger.debug(f"{current_class_name}.{current_method_name} - result: {result}")

        return result["answer"]

    def generate_relative_advice(self, jg, sb, sb_tmp, ext):
        """
        상대적 기재사항에 대한 LLM 조언 생성
        """
        # 로깅을 위한 정보
        current_class_name = self.__class__.__name__
        current_method_name = inspect.currentframe().f_code.co_name

        response_schemas = [
            ResponseSchema(
                name="적법성", description="The answer to the user's question.,"
            ),
            ResponseSchema(
                name="정관과 법령의 비교",
                description="The answer to the user's question.,",
            ),
            ResponseSchema(
                name="관련법령 존재 유무",
                description="The answer to the user's question.,",
            ),
            ResponseSchema(
                name="타 정관 조항", description="The answer to the user's question.,"
            ),
            ResponseSchema(
                name="총평", description="The answer to the user's question.,"
            ),
            ResponseSchema(
                name="적법 여부", description="The answer to the user's question.,"
            ),
        ]
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_template(
            GENERATE_REL_ADVICE_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        )

        chain = prompt | self.llm | output_parser

        chain = chain.with_config(
            {
                "run_name": inspect.currentframe().f_code.co_name,
                "tags": [self.llm.model_name],
            }
        )

        result = chain.invoke({"jg": jg, "sb": sb, "sb_tmp": sb_tmp, "ext":ext})
        logger.debug(f"{current_class_name}.{current_method_name} - result: {result}")

        return result

    def generate_absolute_advice(self, jg):
        """
        절대적 기재사항에 대한 LLM 조언 생성
        """
        # 로깅을 위한 정보
        current_class_name = self.__class__.__name__
        current_method_name = inspect.currentframe().f_code.co_name

        response_schemas = [
            ResponseSchema(
                name="목적", description="The answer to the user's question."
            ),
            ResponseSchema(
                name="상호", description="The answer to the user's question."
            ),
            ResponseSchema(
                name="회사가 발행할 주식의 총수",
                description="The answer to the user's question.",
            ),
            ResponseSchema(
                name="액면주식을 발행하는 경우 1주의 금액",
                description="The answer to the user's question.",
            ),
            ResponseSchema(
                name="회사의 설립시에 발행하는 주식의 총수",
                description="The answer to the user's question.",
            ),
            ResponseSchema(
                name="본점의 소재지", description="The answer to the user's question."
            ),
            ResponseSchema(
                name="회사가 공고를 하는 방법",
                description="The answer to the user's question.",
            ),
            ResponseSchema(
                name="발기인의 성명, 주소, 주민등록번호",
                description="The answer to the user's question.",
            ),
            ResponseSchema(
                name="최종 적법 여부", description="The answer to the user's question."
            ),
        ]
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_template(
            GENERATE_ABS_ADVICE_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        )

        chain = prompt | self.llm | output_parser

        chain = chain.with_config(
            {
                "run_name": inspect.currentframe().f_code.co_name,
                "tags": [self.llm.model_name],
            }
        )

        result = chain.invoke({"jg": jg})
        logger.debug(f"{current_class_name}.{current_method_name} - result: {result}")

        return result

    def rewrite_junyong(self, jg_original, jg_junyong):
        current_class_name = self.__class__.__name__
        current_method_name = inspect.currentframe().f_code.co_name

        response_schemas = [
            ResponseSchema(
                name="재작성 조항", description="The answer to the user's question."
            )
        ]

        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()


        prompt = ChatPromptTemplate.from_template(
            REWRITE_JUNYONG_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        )

        # chain 생성 (LLM 사용)
        chain = prompt | self.llm | output_parser

        # 태그 및 이름 설정
        chain = chain.with_config(
            {
                "run_name": current_method_name,
                "tags": [self.llm.model_name],
            }
        )

        # LLM 응답 호출
        result = chain.invoke({"jg_original": jg_original, "jg_junyong": jg_junyong})

        # 응답 결과 로깅
        logger.debug(f"{current_class_name}.{current_method_name} - result: {result}")

        return result