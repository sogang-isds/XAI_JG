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