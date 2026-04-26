"""Gradio app entrypoint for the smart QA assistant."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from qa_engine import SmartQAEngine


engine = SmartQAEngine()


def respond(message: str, history: list[tuple[str, str]]) -> tuple[str, list[tuple[str, str]]]:
    answer = engine.answer(message, history)
    updated_history = history + [(message, answer)]
    return "", updated_history


def upload_knowledge(file_path: str | None) -> str:
    if not file_path:
        return "请先选择 TXT / MD / CSV 文件。"
    try:
        added_count = engine.load_knowledge_file(file_path, append=True)
        file_name = Path(file_path).name
        if added_count == 0:
            return f"文件 {file_name} 上传成功，但未识别到有效问答对。"
        return f"文件 {file_name} 上传成功，新增 {added_count} 条知识。"
    except Exception as exc:  # noqa: BLE001
        return f"导入失败：{exc}"


with gr.Blocks(title="智能问答助手") as demo:
    gr.Markdown(
        """
        # 基于 Gradio 的智能问答助手
        - 支持多轮对话
        - 支持简单数学表达式计算
        - 支持上传 TXT / MD / CSV 知识库进行检索问答
        """
    )

    with gr.Row():
        knowledge_file = gr.File(
            label="上传知识库文件",
            file_types=[".txt", ".md", ".csv"],
            type="filepath",
        )
        upload_btn = gr.Button("导入知识库", variant="secondary")

    upload_status = gr.Markdown("你可以先上传知识库，也可以直接开始提问。")

    chatbot = gr.Chatbot(label="对话窗口", height=420)
    with gr.Row():
        user_input = gr.Textbox(
            label="你的问题",
            placeholder="例如：什么是 Gradio？或 25 * (8 + 2) 等于多少？",
            scale=8,
        )
        send_btn = gr.Button("发送", variant="primary", scale=1)

    clear_btn = gr.Button("清空对话")

    user_input.submit(respond, [user_input, chatbot], [user_input, chatbot])
    send_btn.click(respond, [user_input, chatbot], [user_input, chatbot])
    clear_btn.click(lambda: [], outputs=chatbot)
    upload_btn.click(upload_knowledge, inputs=knowledge_file, outputs=upload_status)


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
