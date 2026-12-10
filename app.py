"""Local Gradio demo for CLIP classification and image gallery search."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image

from clip_lab.config import load_yaml
from clip_lab.gallery import DEFAULT_INDEX, GalleryIndex
from clip_lab.model import ClipModel


class DemoService:
    def __init__(self, model: ClipModel, gallery: GalleryIndex | None, gallery_error: str | None) -> None:
        self.model = model
        self.gallery = gallery
        self.gallery_error = gallery_error

    def classify(self, image: Image.Image | None, candidates: str) -> dict[str, Any]:
        """Zero-shot classification with arbitrary labels: [1, 512] @ [512, L] -> [1, L]."""
        if image is None:
            return {"error": "Upload an image first."}
        labels = [line.strip() for line in candidates.replace(",", "\n").splitlines() if line.strip()]
        if not labels:
            return {"error": "Enter at least one candidate label or description."}
        embeddings = self.model.encode_images([image.convert("RGB")])
        text_embeddings = self.model.encode_texts(labels)
        scores = (embeddings @ text_embeddings.T)[0]
        order = np.argsort(scores)[::-1]
        return {
            "results": [
                {"label": labels[int(index)], "similarity_score": float(scores[int(index)])}
                for index in order
            ],
            "score_note": "Scores are relative CLIP similarities, not calibrated probabilities.",
        }

    def search(self, query_type: str, text_query: str, image_query: Image.Image | None, top_k: int) -> tuple[str, list[tuple[str, str]]]:
        """Encode the query, then delegate to .search()."""
        if self.gallery is None:
            return self.gallery_error or "Gallery is unavailable. Build the local index first.", []
        if query_type == "Text query":
            if not text_query.strip():
                return "Enter a text query.", []
            query_embedding = self.model.encode_texts([text_query.strip()])[0]
        else:
            if image_query is None:
                return "Upload an image query.", []
            query_embedding = self.model.encode_images([image_query.convert("RGB")])[0]
        try:
            results = self.gallery.search(query_embedding, int(top_k))
        except ValueError as exc:
            return str(exc), []
        gallery_items = []
        for entry, score in results:
            caption = f"{entry['label']} · {entry['id']} · similarity {score:.3f}"
            gallery_items.append((str(self.gallery.image_path(entry)), caption))
        return "Similarity scores show relative match strength; they are not calibrated probabilities.", gallery_items


def create_demo(index_path: str | Path = DEFAULT_INDEX) -> gr.Blocks:
    """Build the Gradio interface that wires the buttons to the two methods above."""
    config = load_yaml("configs/eval/oxford_iiit_pet.yaml")
    model_config = config["model"]
    model = ClipModel(model_config["id"], revision=model_config["revision"])
    gallery: GalleryIndex | None
    gallery_error: str | None
    try:
        gallery = GalleryIndex(index_path, expected_model_revision=model_config["revision"])
        gallery_error = None
    except (OSError, ValueError) as exc:
        gallery = None
        gallery_error = str(exc)
    service = DemoService(model, gallery, gallery_error)

    with gr.Blocks(title="Lab 03 · CLIP Explorer") as demo:
        gr.Markdown(
            "# CLIP Explorer\n"
            "Local demo for zero-shot classification and cross-modal search. "
            "Similarity scores are relative model scores, not probabilities."
        )
        with gr.Tab("Zero-shot classification"):
            with gr.Row():
                image_input = gr.Image(type="pil", label="Image")
                candidate_input = gr.Textbox(
                    lines=8,
                    label="Candidate labels or descriptions",
                    placeholder="one candidate per line, for example:\nA photo of a Siamese cat\nA photo of a beagle dog",
                )
            classify_button = gr.Button("Compare image and labels", variant="primary")
            classification_output = gr.JSON(label="Ranked similarity scores")
            classify_button.click(
                service.classify,
                inputs=[image_input, candidate_input],
                outputs=classification_output,
            )

        with gr.Tab("Image gallery search"):
            query_type = gr.Radio(
                choices=["Text query", "Image query"],
                value="Text query",
                label="Query type",
            )
            text_query = gr.Textbox(label="Text query", placeholder="A small brown dog on grass")
            image_query = gr.Image(type="pil", label="Image query")
            top_k = gr.Slider(1, 20, value=6, step=1, label="Top results")
            search_button = gr.Button("Search gallery", variant="primary")
            search_note = gr.Markdown()
            gallery_output = gr.Gallery(label="Nearest gallery images", columns=3, height="auto")
            search_button.click(
                service.search,
                inputs=[query_type, text_query, image_query, top_k],
                outputs=[search_note, gallery_output],
            )

        gr.Markdown(
            "The gallery uses a small, deterministic sample from the Oxford-IIIT Pet **trainval** split. "
            "Uploaded images are used for inference and are not added to the gallery."
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Lab 03 CLIP demo")
    parser.add_argument("--gallery-index", default=str(DEFAULT_INDEX))
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()
    create_demo(args.gallery_index).launch(server_name=args.server_name, server_port=args.server_port, share=False)


if __name__ == "__main__":
    main()
