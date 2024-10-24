# XAI Law API 정의서

API의 동작은 아래 URL에서 확인하실 수 있습니다.

- 서버 URL: https://sogang.lifefeel.com/xai_law/



API의 동작의 순서는 아래와 같습니다.

```mermaid
sequenceDiagram
  autonumber
  actor A as client
  participant API Server
  participant Message Queue
  participant JG Worker
  participant GPT4 API
  A->>API Server: /analyze
  API Server-->>A: response uid + 정관 파싱 결과
  par 각 조항에 대한 답변 생성 (병렬처리)
    API Server-)Message Queue:Task 실행(async)
    Message Queue-)JG Worker: 정관 분석 요청
    JG Worker->>GPT4 API: 절대적 기재사항 생성 요청
    JG Worker-->>A: 절대적 기재사항(callback)
    JG Worker->>GPT4 API: 상대적 기재사항 생성 요청
    JG Worker-->>A: 상대적 기재사항(callback)
  end

```



## API 목록

### 정관 분석 요청

- **URL**: `/analyze`

- **Method**: `POST`

- **Path Parameters**:

  - `file`: 정관 파일 (.txt 파일을 multipart/form-data로 전송)
  - `callback_url`: callback을 받고자 하는 URL 주소
  - `is_public_company`: 상장회사 여부(0: 비상장사, 1: 상장사)

- **Response**:

  - **Type**: `Content-Type: application/json`

  - **data**:

    - `document`: parser에 의해 각 장별로 분리된 내용

      - 형식 예:

        ```json
        [
          {
            "title": "제 1장 총 칙",
            "content": "제 1조(상호)..."
          },
          {
            "title": "제 2장 주식과 주권",
            "content": "제 5조(주식의 총수)..."
          }
        ]
        ```

    - `uid`: 생성된 고유값

#### 상태 코드

| 코드번호 | 이름                       | 의미                                       |
| -------- | -------------------------- | ------------------------------------------ |
| 160      | INVALID_DOCUMENT           | document의 형식이 부적절한 경우            |
| 200      | SUCCESS                    | 성공                                       |
| 500      | NO_FILE_PART               | 파일 업로드 시 file 관련 필드가 없는 경우  |
| 501      | NO_SELECTED_FILE           | 파일 업로드 시 선택한 파일이 없는 경우     |
| 502      | NOT_ALLOWED_FILE_EXTENSION | 파일 업로드 시 지원되지 않는 확장자인 경우 |



## Callback 정의

callback은 `/analyze` 요청 시 `callback_url` 변수에 설정한 URL로 응답을 합니다. callback은 절대적 기재사항이 먼저 응답된 후, 상대적 기재사항이 나중에 응답됩니다. 응답의 형식은 아래와 같습니다.

- **Method**: `POST`

- **Response**:

  - **Type**: `Content-Type: application/json`

  - **절대적 기재사항 callback**

    - `uid`: `/analyze` 요청시 생성된 고유값

    - `abs_result`: 절대적 기재사항 결과(dictionary)

      - `purpose`: 회사의 목적

      - `company_name`: 회사의 상호 및 명칭

      - `total_shares`: 회사가 발행할 주식의 총수

      - `par_value_per_share`: 회사가 액면주식을 발행하는 경우 1주의 금액

      - `initial_shares`: 회사의 설립시에 발행하는 주식의 총수

      - `company_location`: 본점의 소재지

      - `announcement_method`: 회사가 공고를 하는 방법

      - `founder_info`: 발기인의 성명, 주소, 주민등록번호

      - `legality`: 적접 여부(legal: 적법, illegal: 부적법)

      - `legal_advice`: 부적법한 경우에만 출력

      - **출력 예:**

        ```json
        {
            "purpose": "회사는 자본시장과 금융투자업에 관한 법률에서 정하는 금융투자업을 영위함을 목적으로 한다.",
            "company_name": "한국투자증권주식회사 (Korea Investment & Securities Co., Ltd.)",
            "total_shares": "일십육억주",
            "par_value_per_share": "오천원",
            "initial_shares": "일백만주",
            "company_location": "서울특별시",
            "announcement_method": "회사의 인터넷 홈페이지(http://www.truefriend.com)에 게재한다. 전산장애 또는 부득이한 사유 발생 시 서울특별시에서 발행되는 ‘한국경제신문’과 ‘매일경제신문’에 게재한다.",
            "founder_info": "정관 말미에 기재",
            "legality": "legal",
            "legal_advice": ""
        }
        ```

  - **상대적 기재사항 callback**

    - `uid`: `/analyze` 요청시 생성된 고유값

    - `rel_result`: 상대적 기재사항 결과(list)

      - `paragraph`: 문단 내용

      - `related_law`: 상법

      - `related_law2`: 상법 시행령

      - `legal_advice`: 변호사 조언 내용

      - `legality`: 적접 여부(legal: 적법, illegal: 부적법, review: 검토 필요)

      - `document_idx`: document에 해당하는 인덱스 정보를 `[i, j]`를 출력( 참고:`document[i][j]`

      - **출력 예:**

        ```json
        [
          {
            "paragraph": "제1조(상호) 이 회사는 한국투자증권주식회사(이하 “회사”라 한다)라 한다. 영문으로는 Korea Investment & Securities Co., Ltd.(약칭 “KIS”)라 한다.",
            "related_law": "제19조(회사의 상호)\n회사의 상호에는 그 종류에 따라 합명회사, 합자회사, 유한책임회사, 주식회사 또는 유한회사의 문자를 사용하여야 한
        다.",
            "related_law2": "\n",
            "legal_advice": "사용자 정관 조항은 상법 제19조에 따라 주식회사의 문자를 상호에 포함하고 있어 적법합니다. 따라서 별도의 수정사항은 없습니다.",
            "legality": "legal",
            "document_idx": [
                0,
                0
            ]
        	}
        ]
        ```

### Callback 테스트

`/analyze` 요청으로 생성된 결과를 이용하여 callback으로 리턴을 하도록 구현되어 있습니다. 위에 정의된 형식으로 callback이 잘 되는지를 테스트하기 위해서는 아래 주소로 요청을 하시면 됩니다. 

- **URL**: `/callback_test`
- **Method**: `POST`
- **Path Parameters**:  
  - `callback_url`: callback을 받고자 하는 URL 주소
  - `uid`: `/analyze` 요청시 생성된 uid
- **Response**: 
  - **Type**: `Content-Type: application/json`
  - 성공 시 `SUCCESS(200)` 코드를 리턴



## 공통 상태 코드

| 코드번호 | 이름                       | 의미                                               |
| -------- | -------------------------- | -------------------------------------------------- |
| 100      | UNKNOWN_ERROR              | 에러의 종류를 특정하기 어려울 때 출력              |
| 101      | NO_SERVER_RESPONSE         | 내부 추론서버가 응답을 하지 않을 경우              |
| 102      | INVALID_PARAMETER          | GET/POST에서 값을 넘기지 않거나 적절하지 않은 경우 |
| 160      | INVALID_DOCUMENT           | document의 형식이 부적절한 경우                    |
| 200      | SUCCESS                    | 성공                                               |
| 300      | TIMEOUT                    | 타임아웃                                           |
| 500      | NO_FILE_PART               | 파일 업로드 시 file 관련 필드가 없는 경우          |
| 501      | NO_SELECTED_FILE           | 파일 업로드 시 선택한 파일이 없는 경우             |
| 502      | NOT_ALLOWED_FILE_EXTENSION | 파일 업로드 시 지원되지 않는 확장자인 경우         |