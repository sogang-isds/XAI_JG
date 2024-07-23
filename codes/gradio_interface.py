import gradio as gr
from .relative_legal_advisor import RELLegalAdvisor
from .absolute_legal_advisor import ABSLegalAdvisor

class GradioInterface:
    def __init__(self, cache_dir, type):
        if type == 'rel' or type == 'relative':
            self.advisor = RELLegalAdvisor(cache_dir)
        elif type == 'abs' or type == 'absolute':
            self.advisor = ABSLegalAdvisor(cache_dir)
        else:
            raise ValueError("Invalid type. Use 'rel' for relative or 'abs' for absolute.")
        self.data_cache = {}

    def create_interface(self, ids):
        with gr.Blocks() as iface:
            selected_id = gr.Dropdown(choices=ids, label="Select ID, 다른 회사 ID를 선택하면 처리 시간이 초기화 됩니다.")
            index_dropdown = gr.Dropdown(label="Select Index")

            with gr.Row():
                with gr.Column():
                    result_text = gr.Textbox(label="정관 내용")
                    law_text = gr.Textbox(label="상법")
                with gr.Column():
                    advice_text = gr.Textbox(label="변호사 조언")

            selected_id.change(fn=self.update_indices, inputs=selected_id, outputs=[index_dropdown, result_text])
            index_dropdown.change(fn=self.advisor.display_results, inputs=[selected_id, index_dropdown], outputs=[result_text, law_text, advice_text])

        iface.launch(share=True)
        
    def update_indices(self, selected_id):
        indices, messages = self.advisor.cache_data(selected_id)
        return gr.update(choices=indices), messages
