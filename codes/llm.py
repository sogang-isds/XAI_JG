import inspect
import os
import pickle
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
from openai import OpenAI


def get_embedding(text):
    client = OpenAI()
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-large",  # 또는 다른 임베딩 모델을 선택할 수 있습니다.
    )
    return response.data[0].embedding


def get_embeddings(text_list: list):
    client = OpenAI()
    response = client.embeddings.create(
        input=text_list,
        model="text-embedding-3-large",  # 또는 다른 임베딩 모델을 선택할 수 있습니다.
    )

    embeddings = []
    for data in response.data:
        embeddings.append(data.embedding)
    return embeddings


def generate_paragraph_vectors(text_list, vector_file):
    if os.path.exists(vector_file):
        paragraph_vectors = pickle.load(open(vector_file, "rb"))
        return np.array(paragraph_vectors)

    paragraph_vectors = get_embeddings(text_list)

    # save
    pickle.dump(paragraph_vectors, open(vector_file, "wb"))

    return np.array(paragraph_vectors)


GENERATE_LABLE_PROMPT = """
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


class LawAdvisorLLM:
    def __init__(self, model_name):
        self.llm = ChatOpenAI(model=model_name)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    def generate_label(self, jg, category_list, jg_category):
        category = f"""* {jg_category[category_list[0]]}
* {jg_category[category_list[1]]}
* {jg_category[category_list[2]]}
* {jg_category[category_list[3]]}
* {jg_category[category_list[4]]}
* 관련 조항 없음"""

        response_schemas = [
            ResponseSchema(
                name="answer", description="The answer to the user's question."
            )
        ]
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_template(
            GENERATE_LABLE_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        )

        chain = prompt | self.llm | output_parser

        chain = chain.with_config(
            {
                "run_name": inspect.currentframe().f_code.co_name,
                "tags": [self.llm.model_name],
            }
        )

        result = chain.invoke({"category": category, "jg": jg})

        return result["answer"]
