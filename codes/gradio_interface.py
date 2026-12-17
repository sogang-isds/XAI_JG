import os
import shutil
import gradio as gr

from common import APP_ROOT
from config import GPT_MODEL
from utils.splitter import JeongguanSplitterDocx
from .legal_advisor import LegalAdvisor
from .jb_import_file import *

# Example articles of incorporation shipped with the repo, with precomputed results
# so the demo can be tried without an OpenAI API key.
EXAMPLES_DIR = os.path.join(APP_ROOT, "examples")
EXAMPLE_FILES = [
    os.path.join(EXAMPLES_DIR, name)
    for name in ("example_kis.docx", "example_genotech.docx")
]

# Display labels for the absolute-requirement review result, in display order.
ABS_RESULT_LABELS = [
    ("company_name", "상호"),
    ("purpose", "목적"),
    ("total_shares", "발행할 주식의 총수"),
    ("par_value_per_share", "1주의 금액"),
    ("initial_shares", "설립 시 발행하는 주식의 총수"),
    ("company_location", "본점 소재지"),
    ("announcement_method", "공고 방법"),
    ("founder_info", "발기인의 성명·주소·주민등록번호"),
]
LEGALITY_LABELS = {
    "legal": "적법 (절대적 기재사항이 모두 기재됨)",
    "illegal": "보완 필요 (누락된 절대적 기재사항이 있음)",
}


def format_abs_result(abs_result):
    """Render the absolute-requirement review result as readable text."""
    if not isinstance(abs_result, dict):
        return "" if abs_result is None else str(abs_result)

    legality = abs_result.get("legality", "")
    lines = [f"판정: {LEGALITY_LABELS.get(legality, legality or '-')}"]
    if abs_result.get("legal_advice"):
        lines.append(f"검토 의견: {abs_result['legal_advice']}")
    lines.append("")
    for key, label in ABS_RESULT_LABELS:
        value = str(abs_result.get(key) or "").strip()
        lines.append(f"• {label}: {value or '(기재 없음)'}")
    return "\n".join(lines)


class GradioInterface:
    def __init__(self, cache_dir):

        self.advisor = None
        self.cache_dir = cache_dir
        self.current_id = None
        self.current_cache = None
        self.cache_result_path = None

    def display_results(self, selected_index):
        selected_index = int(selected_index)
        jo_text, combined_law_text, advice_text, abs_result, jus = self.advisor.display_results(selected_index)

        if selected_index in self.advisor.abs_indices:
            return jo_text, combined_law_text, advice_text, gr.update(value=format_abs_result(abs_result), visible=True), jus
        else:
            return jo_text, combined_law_text, advice_text, gr.update(value="", visible=False), jus
        
    def run_relative_analysis(self, is_public_company):

        is_public_company = True if is_public_company == "예" else False
        
        if self.advisor:
            self.advisor.is_public_company = is_public_company
        self.advisor.analyze_relatives()
        # Build choices from the analysis result rows so every choice can be displayed.
        indices = [
            (f"{i}: {str(jo)[:40]}", str(i))
            for i, jo in enumerate(self.advisor.df_cache["입력 정관"])
        ]
        
        if os.path.exists(self.cache_result_path):
            return gr.update(choices=indices), gr.update(visible=True, value=self.cache_result_path)
        else:
            return gr.update(choices=indices), gr.update(visible=False)

    def create_interface(self, ids):
        with gr.Blocks() as iface:

            gr.Markdown(f"# 생성형 AI 기반 정관 검토")

            uploaded_file = gr.File(
                label="Upload Word File (회사 정관 Word 파일 업로드)",
                file_types=[".docx", ".pdf"],
            )
            gr.Examples(
                examples=[[path] for path in EXAMPLE_FILES],
                inputs=uploaded_file,
                label="예제 정관 (미리 계산된 결과가 있어 API 키 없이 볼 수 있습니다)",
            )

            index_dropdown = gr.Dropdown(label="Select Index(조항 번호 선택)")
            abs_advice = gr.Textbox(label="절대적 기재사항 검토 내역")
            
            """
            # 상장 여부 선택
            """
            is_public_radio = gr.Radio(
            label="상장 여부", 
            choices=["예", "아니오"], 
            value="예"  # 기본값을 True로 설정
            )
            
            """
            # 상대적 기재사항 실행
            """
            relative_analysis_button = gr.Button("Run Relative Analysis")

            with gr.Row():
                with gr.Column():
                    result_text = gr.Textbox(label="정관 내용")
                    combined_law_text = gr.Textbox(label="관련 법령")
                with gr.Column():
                    advice_text = gr.Textbox(label="변호사 조언")
                    jus = gr.Textbox(label="적법 여부")
                    
            """
            # 결과 파일 다운로드
            """       
            download_output = gr.File(label="Download cache_result.xlsx", visible=False)

            uploaded_file.change(
                fn=self.process_uploaded_file,
                inputs=uploaded_file,
                outputs=[index_dropdown, abs_advice],
            )

            relative_analysis_button.click(
                fn=self.run_relative_analysis,
                inputs=[is_public_radio],
                outputs=[index_dropdown, download_output],
            )

            index_dropdown.change(
                fn=self.display_results,
                inputs=[index_dropdown],
                outputs=[
                    result_text,
                    combined_law_text,
                    advice_text,
                    abs_advice,
                    jus,
                ],
            )
            
        # Host/port default to 127.0.0.1:7860; override with GRADIO_SERVER_NAME / GRADIO_SERVER_PORT.
        iface.launch(share=False)

    def process_uploaded_file(self, uploaded_file):
        file_path = uploaded_file.name
        file_name = os.path.basename(file_path)
        file_extension = file_path.split(".")[-1].lower()  

        if file_extension == "pdf":
            return gr.update(visible=False), "PDF 파일은 처리할 수 없습니다. Word(.docx) 파일을 업로드해주세요."

        elif file_extension == "docx":
            extracted_text = extract_text_from_docx(file_path)

            clauses = txt_to_json(extracted_text)
            company_id = file_name.replace(".docx", "")
            cache_dir = os.path.join(self.cache_dir, company_id)

            example_cache = os.path.join(EXAMPLES_DIR, "cache", company_id)
            if file_name in map(os.path.basename, EXAMPLE_FILES) and os.path.isdir(example_cache):
                shutil.copytree(example_cache, cache_dir, dirs_exist_ok=True)

            self.advisor = LegalAdvisor(
                input_data=clauses,
                cache_dir=cache_dir,
                gpt_model=GPT_MODEL
            )

            self.cache_result_path = os.path.join(cache_dir, 'cache_result.xlsx')

            self.advisor.analyze_absolutes()
            abs_result = self.advisor.get_absolute_result()

            return gr.update(visible=True), format_abs_result(abs_result)
        
        else:
            return gr.update(visible=False), "지원되지 않는 파일 형식입니다."
        
    def download_cache_result(self):
        if hasattr(self, 'cache_result_path') and os.path.exists(self.cache_result_path):
            return self.cache_result_path, gr.update(visible=False)
        else:
            return None, gr.update(value="파일이 존재하지 않습니다.", visible=True)

