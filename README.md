# 카테고리(상법) 검색기 및 변호사조언 생성 코드

## Working Tree

```
📦demo_july_2024
 ┣ 📂codes(if you need to add some functions, add here as .py file and import in main)
 ┃ ┣ 📜__init__.py
 ┃ ┣ 📜absolute_legal_advisor.py
 ┃ ┣ 📜gradio_interface.py
 ┃ ┣ 📜jb_import_file.py
 ┃ ┣ 📜jb_use_files.py
 ┃ ┗ 📜relative_legal_advisor.py
 ┣ 📂data(common datas such as commercial law, std AoI, and their embedding vectors)
 ┃ ┣ 📂company(add json and embedding vectors for other companies)
 ┃ ┃ ┣ 📜1149_list_jo.json
 ┃ ┃ ┣ 📜1981_list_jo.json
 ┃ ┃ ┣ 📜1_list_jo.json
 ┃ ┃ ┣ 📜2541_list_jo.json
 ┃ ┃ ┣ 📜999_list_jo.json
 ┃ ┣ 📜all.txt
 ┃ ┣ 📜category_rewriting_include_sb_rel_gpt_0715.csv
 ┃ ┣ 📜category_rewriting_include_sb_rel_gpt_0715_copy.json
 ┃ ┣ 📜embedding_category_rewriting_include_sb_all_gpt_0715.txt
 ┃ ┣ 📜sangbub_jo_prompt.json
 ┃ ┣ 📜sb_name_index.json
 ┃ ┣ 📜standard_large_list_jo.json
 ┃ ┗ 📜기재사항_final.json
 ┣ 📂data_cache(result are saved into this directory)
 ┃ ┣ 📜1149_abs_cache.csv
 ┃ ┣ 📜1149_res_cache.csv
 ┃ ┣ 📜1981_abs_cache.csv
 ┃ ┣ 📜1981_res_cache.csv
 ┃ ┣ 📜1_abs_cache.csv
 ┃ ┣ 📜1_res_cache.csv
 ┃ ┣ 📜2541_abs_cache.csv
 ┃ ┗ 📜2541_res_cache.csv
 ┣ 📂data_cache_en(deprecated)
 ┃ ┣ 📜1149_abs_cache.csv
 ┃ ┣ 📜1981_abs_cache.csv
 ┃ ┣ 📜1_abs_cache.csv
 ┃ ┣ 📜1_res_cache.csv
 ┃ ┗ 📜2541_abs_cache.csv
 ┣ 📜README.md
 ┣ 📜conda_requirements.yaml
 ┗ 📜main.py
```

## Usage
### Install conda package

```bash
conda env create -f conda_requirements.yaml
conda activate demo_july_2024
```

### Copy config file

`config.example.py` 파일을 복사 하여 `config.py` 파일을 생성한다.

아래의 `YOUR_KEY` 항목에 개인이 발급한 키 값을 입력한다(config.py 파일은 git 저장소에서 관리되지 않도록 예외처리함)

```python
# OpenAI Model
OPENAI_API_KEY = "YOUR_KEY"

# LangSmith Info
LANGCHAIN_PROJECT = "XAI_Jeongguan - Dev"
LANGSMITH_API_KEY = "YOUR_KEY"
```



### Run

type: type of the search (select between **absolute(abs)** or **relative(rel)** category in articles of incorporation)

companies: companies to search, put ids seperated with "," without blank spaces. default is "all”

```bash
# if you want to check the absolute ones 
python main.py --type absolute
```

```bash
# if you want to check the relative ones
python main.py --type relative
```

```bash
# if you want to use ids by yourself
python main.py --type relative --companies 1,1149,1981
```



### Todo

1. 현재는 회사 목록을 띄워주고 있기 때문에, 새로운 회사가 들어올 때 파싱 하고 임베딩 벡터를 생성하는 코드를 추가해야 함. import_file에 추가할지 make_embedding으로 따로 만들지 고민중
2. ~~회사 목록이 코드내에 직접 선언되어 있어서, 회사 추가 시 코드를 직접 수정해야 함.~~ (해결) 
    1. all.txt에 추가하는 회사 id를 직접 넣어서 자동으로 드롭다운 생성될 수 있도록 하였음.
    2. 그럼에도 불구하고, 원하는 회사 id를 한두개만 드롭다운으로 보여주고 싶으면 인자를 줄 것.
3. 프롬프트 변화에 따른 출력 폴더 새롭게 생성 및 저장하는 부분 구현하기
