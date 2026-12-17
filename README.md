# XAI_JG: 정관 검토 및 법률 조언 생성기

회사 정관(articles of incorporation)을 상법 조항과 표준 정관에 대조해 검토하고, LLM으로 변호사 조언 형태의 설명을 생성하는 프로젝트입니다. 정관의 각 조항을 상법상 절대적 기재사항과 상대적 기재사항으로 나누어 검색(BM25 + 임베딩 코사인 유사도)하고, GPT 모델이 조항별 검토 의견을 작성합니다.

구성 요소는 다음과 같습니다.

- **Gradio 데모** (`main.py`): 회사 정관 Word(.docx) 파일을 올려 조항별 검토 결과를 확인하는 웹 UI
- **API 서버** (`web_server.py`): 정관 텍스트 파일을 받아 파싱하고, 분석 작업을 메시지 큐로 넘기는 Flask 서버
- **분석 워커** (`tasks/xai_llm_law.py`): 메시지 큐에서 작업을 받아 조항별 분석 결과를 callback URL로 보내는 Celery 워커

## 디렉터리 구조

```
codes/          검색·LLM 호출·Gradio UI 등 핵심 로직
data/           상법 조항, 표준 정관, 카테고리 데이터와 임베딩, 회사 정관 데이터
  company/      회사별 조항 분리 결과(*_list_jo.json)
  raw_text/     회사 정관 원문 텍스트
docker/         Docker 이미지 빌드·실행 스크립트
docs/API.md     API 서버 명세
examples/       데모용 예제 정관(.docx)과 미리 계산한 검토 결과
tasks/          Celery 워커
templates/      API 서버 테스트 페이지
tests/          테스트 코드
utils/          정관 파서 등 유틸리티
```

## 설치

Python 3.9 기준입니다.

```bash
pip install -r requirements.txt
```

conda를 쓰는 경우 다음 명령으로도 환경을 만들 수 있습니다.

```bash
conda env create -f conda_requirements.yaml
conda activate demo_july_2024
```

## 설정

`config.example.py`를 복사해 `config.py`를 만들고 본인의 키를 입력합니다. `config.py`는 `.gitignore`에 등록되어 있으므로 커밋되지 않습니다.

```bash
cp config.example.py config.py
```

| 항목 | 설명 |
|---|---|
| `OPENAI_API_KEY` | OpenAI API 키. 새 정관을 분석할 때 필요하며, 예제 정관만 볼 때는 비워 두어도 됩니다. 환경변수 `OPENAI_API_KEY`가 있으면 그 값을 우선합니다. |
| `GPT_MODEL` | 사용할 GPT 모델 이름 |
| `LANGSMITH_API_KEY`, `LANGCHAIN_PROJECT` | LangSmith 추적용 키와 프로젝트 이름(선택). 키를 비워 두면 추적을 끕니다. |
| `SERPER_API_KEY` | `codes/graph.py`의 웹 검색(Serper)에 쓰는 키. 환경변수 `SERPER_API_KEY`가 있으면 그 값을 우선합니다. |
| `MQ_*`, `CELERY_TASK_NAME` | API 서버와 워커가 쓰는 RabbitMQ 접속 정보와 큐 이름 |
| `SERVER_PORT`, `URL_PREFIX`, `SERVICE_URL` | API 서버 포트, URL 접두어, 외부 접근 URL |
| `SSL_CERT`, `SSL_KEY` | HTTPS 인증서 경로(선택). 파일이 없으면 HTTP로 실행됩니다. |

## 실행

### Gradio 데모

```bash
python main.py

# 결과 캐시 디렉터리 지정 (기본값 ./data_cache)
python main.py --cache_dir ./data_cache
```

브라우저에서 http://127.0.0.1:7860 을 엽니다. 다른 주소나 포트로 띄우려면 `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT` 환경변수를 지정합니다(예: `GRADIO_SERVER_NAME=0.0.0.0 python main.py`).

사용 순서는 다음과 같습니다.

1. 정관 Word(.docx) 파일을 올리거나, 업로드 칸 아래의 예제 정관을 누릅니다. 절대적 기재사항 검토 결과가 표시됩니다.
2. 상장 여부를 고르고 **Run Relative Analysis**를 누릅니다. 조항별 상대적 기재사항 분석을 실행합니다.
3. **Select Index**에서 조항을 고르면 정관 내용, 관련 법령, 변호사 조언, 적법 여부가 표시됩니다.

예제 정관(`examples/example_kis.docx`, `examples/example_genotech.docx`)은 검토 결과를 미리 계산해 두었으므로 OpenAI API 키 없이 바로 볼 수 있습니다. 새 정관은 조항마다 GPT 모델과 임베딩 API를 호출하므로 API 키가 필요하고 사용량만큼 비용이 듭니다. 분석 결과는 `--cache_dir` 아래 파일 이름별 디렉터리에 저장되며, 같은 이름의 파일을 다시 올리면 저장된 결과를 사용합니다.

### API 서버와 워커

RabbitMQ가 실행 중이어야 하며, 접속 정보는 `config.py`의 `MQ_*` 항목으로 지정합니다.

```bash
export PYTHONPATH=.
python tasks/xai_llm_law.py &   # 분석 워커
python web_server.py            # API 서버
```

엔드포인트와 요청·응답 형식은 [docs/API.md](docs/API.md)를 참고하세요. Docker로 실행하려면 `docker/` 디렉터리의 스크립트를 사용합니다. `docker/.env`에 `COMPOSE_PROJECT_NAME`, `ENVIRONMENT`, `USER`, `USER_PW`, `USER_ID`, `GROUP_ID`, `SSH_PORT`, `WEB_PORT`를 정의한 뒤 `docker-build.sh`, `docker-run.sh`를 실행합니다.

## 데이터

`data/` 아래 파일은 다음과 같이 구성됩니다.

- 상법 조항과 표준 정관: `law_articles.json`, `matched_laws.json`, `standard_large_list_jo.json`, `sangbub_jo_prompt.json`, `sb_name_index.json`, `기재사항_final.json`
- 상법 카테고리 데이터와 OpenAI 임베딩: `category_rewriting_*`, `embedding_category_rewriting_*`, `category_to_jo_result_*`
- 회사 정관: `raw_text/`(원문), `company/`(조항 분리 결과). 회사 목록은 `all.txt`에서 관리합니다.
- 데모 예제: `examples/`의 두 정관은 `data/raw_text/1.txt`, `data/raw_text/102.txt`를 Word 파일로 옮긴 것이고, `examples/cache/`에는 이 정관들에 대해 GPT 모델이 생성한 검토 결과가 들어 있습니다.

`data/raw_text/`, `data/company/`, `examples/`의 정관은 각 회사가 작성한 제3자 문서입니다. 이 문서들에 대한 권리는 각 회사에 있으며, 이 저장소의 Apache License 2.0이 적용되지 않습니다.

## 라이선스

소스 코드는 [Apache License 2.0](LICENSE)으로 배포합니다. 데이터의 권리 관계는 [NOTICE](NOTICE)와 위의 데이터 절을 참고하세요.

Copyright 2024 Sogang University ISDS Lab
