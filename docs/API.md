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

callback은 `/analyze` 요청 시 `callback_url` 변수에 설정한 URL로 응답을 합니다. 응답의 형식은 아래와 같습니다.

- **Method**: `POST`

- **Response**:

  - **Type**: `Content-Type: application/json`

  - **절대적 기재사항 callback**
    - `uid`: `/analyze` 요청시 생성된 고유값
    - `abs_result`: 절대적 기재사항 결과
  - **상대적 기재사항 callback**
    - `uid`: `/analyze` 요청시 생성된 고유값
    - `rel_result`: 상대적 기재사항 결과
    - `paragraph_idxs`: document에 해당하는 각 문단의 index 정보를 출력

callback은 절대적 기재사항이 먼저 응답된 후, 상대적 기재사항이 나중에 응답됩니다.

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



