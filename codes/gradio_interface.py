import os
import gradio as gr

from common import APP_ROOT
from .relative_legal_advisor import RELLegalAdvisor
from .absolute_legal_advisor import ABSLegalAdvisor

TYPE_RELATIVE = "rel"
TYPE_ABSOLUTE = "abs"


def check_type(type):
    if type == "rel" or type == "relative":
        return TYPE_RELATIVE
    elif type == "abs" or type == "absolute":
        return TYPE_ABSOLUTE
    else:
        return None


class GradioInterface:
    def __init__(self, cache_dir, type):
        type_name = check_type(type)
        if type_name is None:
            raise ValueError(
                "Invalid type. Use 'rel' for relative or 'abs' for absolute."
            )

        self.advisor = None
        self.cache_dir = cache_dir
        self.type = type_name
        self.current_id = None
        self.current_cache = None

    def display_results(self, selected_index):
        return self.advisor.display_results(selected_index)

    def create_interface(self, ids, type):
        with gr.Blocks() as iface:
            if type == "rel" or type == "relative":
                title = "상대적 기재사항"
            elif type == "abs" or type == "absolute":
                title = "절대적 기재사항"
            else:
                title = "N/A"
            gr.Markdown(f"# 생성형 AI 기반 정관 검토({title})")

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
                with gr.Column():
                    advice_text = gr.Textbox(label="변호사 조언")

            selected_id.change(
                fn=self.update_indices,
                inputs=selected_id,
                outputs=[index_dropdown, result_text],
            )
            index_dropdown.change(
                fn=self.display_results,
                inputs=[index_dropdown],
                outputs=[result_text, law_text, advice_text],
            )

        iface.launch(share=False, server_name="0.0.0.0")

    def update_indices(self, selected_id):
        input_file = os.path.join(APP_ROOT, f"data/company/{selected_id}_list_jo.json")

        if self.type == TYPE_RELATIVE:
            self.advisor = RELLegalAdvisor(input_file, cache_dir=self.cache_dir)
        elif self.type == TYPE_ABSOLUTE:
            self.advisor = ABSLegalAdvisor(input_file, cache_dir=self.cache_dir)
        indices = self.advisor.get_jo_indices()
        return gr.update(choices=indices), "데이터가 성공적으로 캐싱되었습니다."
