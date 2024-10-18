import os
import gradio as gr

from common import APP_ROOT
from config import GPT_MODEL
from .legal_advisor import LegalAdvisor


class GradioInterface:
    def __init__(self, cache_dir):

        self.advisor = None
        self.cache_dir = cache_dir
        self.current_id = None
        self.current_cache = None

    def display_results(self, selected_index):
        return self.advisor.display_results(selected_index)

    def create_interface(self, ids):
        with gr.Blocks() as iface:

            gr.Markdown(f"# 생성형 AI 기반 정관 검토")

            selected_id = gr.Dropdown(
                choices=ids,
                label="Select ID(회사 정관 선택)",
                info="다른 회사 ID를 선택하면 처리 시간이 초기화 됩니다.",
            )
            index_dropdown = gr.Dropdown(label="Select Index(조항 번호 선택)")

            with gr.Row():
                with gr.Column():
                    result_text = gr.Textbox(label="정관 내용")
                    law_text = gr.Textbox(label="상법")
                    law_text_2 = gr.Textbox(label="상법시행령")
                with gr.Column():
                    advice_text = gr.Textbox(label="변호사 조언")
                    abs_advice = gr.Textbox(label="절대적 기재사항 검토 내역")
                    jus = gr.Textbox(label="적법 여부")

            selected_id.change(
                fn=self.update_indices,
                inputs=selected_id,
                outputs=[index_dropdown, result_text],
            )
            index_dropdown.change(
                fn=self.display_results,
                inputs=[index_dropdown],
                outputs=[
                    result_text,
                    law_text,
                    law_text_2,
                    advice_text,
                    abs_advice,
                    jus,
                ],
            )

        iface.launch(share=False, server_name="0.0.0.0")

    def update_indices(self, selected_id):
        input_file = os.path.join(APP_ROOT, f"data/company/{selected_id}_list_jo.json")
        
        filename = os.path.basename(input_file)
        cache_dir = os.path.join(self.cache_dir, filename)
        
        self.advisor = LegalAdvisor(
            input_file, cache_dir=cache_dir, gpt_model=GPT_MODEL
        )
        
        # 정관 분석 요청
        self.advisor.analyze_all()

        indices = self.advisor.get_jo_indices()
        return gr.update(choices=indices), "데이터가 성공적으로 캐싱되었습니다."
