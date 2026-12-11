"""
library to install  python -m pip install torch diffusers transformers accelerate safetensors gradio

If Hugging Face requires model access, accept the model terms and authenticate
with ``hf auth login`` before running this script.
"""

from __future__ import annotations

import torch
import gradio as gr
from diffusers import DiffusionPipeline
from PIL import Image

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"


def select_device() -> tuple[str, torch.dtype]:
    """Choose Apple Silicon acceleration when available, otherwise use CPU."""
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load_pipeline() -> tuple[DiffusionPipeline, str]:
    device, dtype = select_device()
    options: dict[str, object] = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }
    if dtype == torch.float16:
        options["variant"] = "fp16"

    pipeline = DiffusionPipeline.from_pretrained(MODEL_ID, **options)
    pipeline.to(device)
    pipeline.enable_attention_slicing()
    return pipeline, device


def create_app() -> gr.Interface:
    pipeline, device = load_pipeline()

    def generate_image(
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        seed: int,
    ) -> Image.Image:
        if not prompt.strip():
            raise gr.Error("Enter a prompt describing the image to generate.")

        generator = torch.Generator(device=device).manual_seed(int(seed))
        result = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        return result.images[0]

    return gr.Interface(
        fn=generate_image,
        inputs=[
            gr.Textbox(
                label="Prompt",
                placeholder="Describe the image you want to generate",
                lines=3,
            ),
            gr.Textbox(label="Negative prompt", lines=2),
            gr.Slider(10, 50, value=30, step=1, label="Inference steps"),
            gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance scale"),
            gr.Number(value=0, precision=0, label="Seed"),
        ],
        outputs=gr.Image(type="pil", label="Generated image"),
        title="Stable Diffusion XL",
        description=(
            f"Running on {device}. The first run downloads the model and may "
            "take several minutes."
        ),
    )


if __name__ == "__main__":
    create_app().queue().launch()
