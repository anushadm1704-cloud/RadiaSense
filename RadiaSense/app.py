"""Gradio web UI:  python app.py  ->  http://127.0.0.1:7860"""
import gradio as gr
from src.predict import Analyzer

analyzer = Analyzer()


def run(image):
    if image is None:
        return None, {}, "Please upload an image."
    res = analyzer.analyze(image)
    return res["heatmap"], res["probabilities"], res["report"]


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="pil", label="Chest X-ray (PNG/JPG)"),
    outputs=[gr.Image(label="Grad-CAM explanation"),
             gr.Label(num_top_classes=8, label="Pathology probabilities"),
             gr.Textbox(label="Draft clinical report", lines=12)],
    title="RadiaSense - Explainable Diagnostic Imaging Assistant",
    description="Upload a chest X-ray. The model flags possible pathologies and shows a heatmap of where it looked. "
                "Decision-support only; not a medical diagnosis.",
)

if __name__ == "__main__":
    demo.launch()
