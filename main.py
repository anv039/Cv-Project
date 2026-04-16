"""Simple Streamlit app for background removal using DeepLabV3."""

import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models.segmentation as seg_models
import torchvision.transforms as T
from PIL import Image

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model_inference.pth"))
IMG_H, IMG_W = 512, 384
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def choose_device() -> torch.device:
    # Priority: Apple Silicon (MPS) -> CUDA -> CPU
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(num_classes: int = 2) -> nn.Module:
    model = seg_models.deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        aux_loss=True,
    )
    in_ch = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    if model.aux_classifier is not None:
        aux_in = model.aux_classifier[4].in_channels
        model.aux_classifier[4] = nn.Conv2d(aux_in, num_classes, kernel_size=1)

    return model


@st.cache_resource
def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    device = choose_device()
    model = build_model().to(device)
    state = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]

    model.load_state_dict(state)
    model.eval()
    return model, device


def run_inference(model: nn.Module, device: torch.device, image: Image.Image):
    image = image.convert("RGB")
    image_np = np.array(image)
    orig_h, orig_w = image_np.shape[:2]

    transform = T.Compose([
        T.Resize((IMG_H, IMG_W)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        pred = output["out"].argmax(1).squeeze().cpu().numpy().astype(np.uint8)

    mask = np.array(Image.fromarray(pred * 255).resize((orig_w, orig_h), Image.NEAREST))
    mask = (mask > 127).astype(np.uint8)

    rgba = Image.fromarray(image_np, "RGB").convert("RGBA")
    alpha = Image.fromarray((mask * 255).astype(np.uint8), "L")
    rgba.putalpha(alpha)
    return rgba, mask


def main():
    st.set_page_config(page_title="BG Remover", page_icon="✂", layout="centered")
    st.title("Background Remover")

    if "result_rgba" not in st.session_state:
        st.session_state.result_rgba = None
    if "result_mask" not in st.session_state:
        st.session_state.result_mask = None
    if "active_input_key" not in st.session_state:
        st.session_state.active_input_key = None
    if "camera_mode" not in st.session_state:
        st.session_state.camera_mode = False

    model_path_input = st.text_input("Model path", value=str(MODEL_PATH))

    try:
        model, device = load_model(Path(model_path_input))
        st.success(f"Model loaded on: {device}")
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.stop()

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    cam_col1, cam_col2 = st.columns(2)
    with cam_col1:
        if not st.session_state.camera_mode:
            if st.button("Use Camera"):
                st.session_state.camera_mode = True
                st.rerun()
    with cam_col2:
        if st.session_state.camera_mode:
            if st.button("Close Camera"):
                st.session_state.camera_mode = False
                st.rerun()

    camera_capture = None
    if st.session_state.camera_mode:
        camera_capture = st.camera_input("Capture from camera")

    selected_source = None
    source_name = ""
    if camera_capture is not None:
        selected_source = camera_capture
        source_name = "camera"
    elif uploaded is not None:
        selected_source = uploaded
        source_name = "upload"

    if selected_source is None:
        st.session_state.result_rgba = None
        st.session_state.result_mask = None
        st.session_state.active_input_key = None
        return

    image_bytes = selected_source.getvalue()
    current_input_key = f"{source_name}:{len(image_bytes)}:{hash(image_bytes)}"

    if st.session_state.active_input_key != current_input_key:
        st.session_state.result_rgba = None
        st.session_state.result_mask = None
        st.session_state.active_input_key = current_input_key

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    st.image(image, caption="Original", width="stretch")

    if st.button("Remove Background", type="primary"):
        with st.spinner("Running inference..."):
            result_rgba, mask = run_inference(model, device, image)
        st.session_state.result_rgba = result_rgba
        st.session_state.result_mask = mask

    if st.session_state.result_rgba is not None:
        st.image(st.session_state.result_rgba, caption="Background Removed", width="stretch")

        show_mask = st.checkbox("Show mask", value=False)
        if show_mask and st.session_state.result_mask is not None:
            st.image((st.session_state.result_mask * 255).astype(np.uint8), caption="Mask", width="stretch")

        out = io.BytesIO()
        st.session_state.result_rgba.save(out, format="PNG")
        st.download_button(
            label="Download PNG",
            data=out.getvalue(),
            file_name="result_nobg.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
