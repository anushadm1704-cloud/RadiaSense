# RadiaSense - Explainable Diagnostic Imaging Assistant (X-Ray & MRI)

Multi-label chest X-ray classifier (ResNet transfer learning) with Grad-CAM
explainability, heatmap-based localization, draft structured report
generation, a Gradio UI, and a FastAPI service with audit logging.

> Educational project. Not a medical device; outputs are not diagnoses.

## Structure
```
RadiaSense/
|-- app.py            Gradio UI
|-- api.py            FastAPI service (/analyze, audit log)
|-- train.py          training (BCE multi-label, AUC metrics)
|-- predict.py        command-line inference
|-- config.py         labels, paths, settings
|-- src/              model, dataset, gradcam, segmentation, report, utils
|-- scripts/          make_demo_data.py, prepare_nih.py
`-- .vscode/          run configurations (F5)
```

## Setup (VS Code, Windows)
1. Unzip, then `File > Open Folder...` -> RadiaSense. Python 3.9-3.12 recommended.
2. Open a terminal (Ctrl+`) and run:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
   (macOS/Linux: `source .venv/bin/activate`)
3. Select the interpreter: Ctrl+Shift+P -> "Python: Select Interpreter" -> `.venv`.

## Quick start (no downloads, synthetic data)
```
python scripts/make_demo_data.py
python train.py --demo
python app.py            # open http://127.0.0.1:7860
```
Or use the Run and Debug panel (F5) configs 1 -> 4. In the UI, upload any image
from `data/images/` to see the heatmap and report.

CLI: `python predict.py data/images/demo_0001.png`
API: `uvicorn api:app --reload` then open http://127.0.0.1:8000/docs

## Real data (NIH ChestX-ray14, Kaggle/NIH)
1. Download the images and `Data_Entry_2017.csv`.
2. `python scripts/prepare_nih.py --entry Data_Entry_2017.csv --images <image_folder>`
3. `python train.py --backbone resnet50 --epochs 10 --images <image_folder>`
   (use a GPU, e.g. Colab / SageMaker Studio Lab, for speed). DICOM files are
   supported at inference time (`.dcm`).

## Roadmap vs. the project brief
| Level | Item | Status |
|---|---|---|
| Basic | ResNet/VGG16 transfer learning | Done |
| Intermediate | Multi-label + Grad-CAM | Done |
| Intermediate | Vision Transformer | Swap backbone in `src/model.py` (timm `vit_base_patch16_224`) |
| Advanced | Segmentation | Grad-CAM localization + Dice metric included; Mask R-CNN needs annotated masks |
| Advanced | Report generation | Template-based + BLEU-4 helper; encoder-decoder (BioWordVec) is the next step |
| Advanced | Frontend | Gradio included; React can call `api.py` |
| Compliance | Audit logging | `logs/audit.log` (hash + top finding, no image data) |
| MRI | Brain tumour | Reuse the pipeline with a Kaggle brain-MRI dataset (binary/4-class) |

## Notes
- Without internet, pretrained weights can't download; the code falls back to random init (use `--no-pretrained` to skip the attempt).
- Grad-CAM "image-left" = patient's right side (radiograph convention).
