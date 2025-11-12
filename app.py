from dataclasses import dataclass
import streamlit as st
import torch
from torchvision import transforms
from models.cnn import resnet34_lstm_model
import tempfile
import os
from decord import VideoReader
from typing import List

# --- Constants ---

CLASS_NAMES = (
    "straight",
    "hook",
    "lbw",
    "catch",
    "pull",
    "flick",
    "square_cut",
    "late_cut",
    "defense",
    "lofted",
    "four",
    "six",
    "sweep",
    "wicket",
    "cover",
)


@dataclass
class C:
    LR = 1e-3
    DATASET_NAME = "CricketEC"
    NUM_CLASSES = 15
    NUM_FRAMES = 24  # Using 24 as defined in the original app config
    BATCH_SIZE = 8
    LSTM_HIDDEN_DIM = 64
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.3
    FC_DROPOUT = 0.4
    TRAIN_SIZE = 0.8
    NUM_WORKERS = 4
    PREFETCH_FACTOR = 6
    NUM_EPOCHS = 40
    WEIGHT_DECAY = 3e-3


device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Pixel Intensity Calculation Functions ---
# These functions are adapted from the dataset.py file.


def _calculate_likelihood(
    frame1_chunks: torch.Tensor, frame2_chunks: torch.Tensor
) -> torch.Tensor:
    """
    Vectorized calculation of likelihood scores between batches of frame chunks.
    Input shapes: (T-1, 16, 56, 56, 3)
    """
    frame1_chunks = frame1_chunks.float()
    frame2_chunks = frame2_chunks.float()

    # m_i and m_i+1: mean intensity values
    # Shape: (T-1, 16, 3)
    m_1 = frame1_chunks.mean(dim=(2, 3))
    m_2 = frame2_chunks.mean(dim=(2, 3))

    # s_i and s_i+1: corresponding variance values
    # Shape: (T-1, 16, 3)
    s_1 = frame1_chunks.var(dim=(2, 3))
    s_2 = frame2_chunks.var(dim=(2, 3))

    # handle zero variance
    s_1[s_1 == 0] = 1
    s_2[s_2 == 0] = 1

    # calculate likelihood ratio components
    a = (s_1 + s_2) / 2
    b = ((m_1 - m_2) / 2) ** 2
    c = (a + b) ** 2
    d = s_1 * s_2

    # Final likelihood ratio per region & channel
    # Shape: (T-1, 16, 3)
    likelihood_ratio = c / d

    # average across the 3 color channels
    # Shape: (T-1, 16)
    avg_likelihood_per_region = likelihood_ratio.mean(dim=2)

    # average across all 16 regions to get one score per frame pair
    # Shape: (T-1)
    frame_scores = avg_likelihood_per_region.mean(dim=1)

    return frame_scores


def _pixel_intensity_sampling(c: C, vr: VideoReader) -> List[int]:
    """
    Calculates pixel intensity changes and returns a list of frame indices.
    """
    nrows, ncols = 4, 4
    # Assuming frame height/width is 224x224
    side_of_region = 224 // nrows
    total_frames = len(vr)

    if total_frames < 2:
        # Not enough frames to compare, return uniform
        indices = torch.linspace(
            0, total_frames - 1, c.NUM_FRAMES, dtype=torch.float32
        ).tolist()
        return [int(i) for i in indices]

    # 1. Batch read all frames.
    # Shape -> (T, H, W, 3)
    all_frames = torch.from_numpy(vr.get_batch(range(total_frames)).asnumpy())

    # 2. Create (T-1) pairs of frames
    # shape -> (T-1, H, W, 3)
    frames_prev = all_frames[:-1]
    frames_curr = all_frames[1:]

    # 3. Vectorize the chunking operation
    def chunk_frames(frames: torch.Tensor) -> torch.Tensor:
        # Input shape: (T-1, 224, 224, 3)
        num_pairs = frames.shape[0]
        return (
            frames.reshape(num_pairs, nrows, side_of_region, ncols, side_of_region, 3)
            .permute(0, 1, 3, 2, 4, 5)  # (T-1, nrows, ncols, 56, 56, 3)
            .reshape(
                num_pairs, -1, side_of_region, side_of_region, 3
            )  # (T-1, 16, 56, 56, 3)
        )

    frame1_chunks = chunk_frames(frames_prev)
    frame2_chunks = chunk_frames(frames_curr)

    # 4. Run vectorized calculation
    # frame_scores shape: (T-1)
    frame_scores = _calculate_likelihood(frame1_chunks, frame2_chunks)

    # 5. Get top indices
    # We add 1 to the index because the score at index 0 corresponds to the change
    # between frame 0 and frame 1 (so it belongs to frame 1).
    k = min(c.NUM_FRAMES - 1, len(frame_scores))
    top_indices = torch.topk(frame_scores, k=k).indices + 1

    # Add frame 0 and sort the final indices
    final_indices = sorted(list(set([0] + top_indices.tolist())))

    # 6. Pad or truncate
    if len(final_indices) > c.NUM_FRAMES:
        final_indices = final_indices[: c.NUM_FRAMES]
    elif len(final_indices) < c.NUM_FRAMES:
        final_indices += [final_indices[-1]] * (c.NUM_FRAMES - len(final_indices))

    return final_indices


# --- Streamlit App Layout ---

st.set_page_config(page_title="Video Classification", layout="centered")
st.title("Cricket Events Classification")


with st.container():
    col1, col2 = st.columns(2)

    with col1:
        sampling_method = st.segmented_control(
            "Sampling", ("Uniform", "Pixel Intensity")
        )

    with col2:
        backbone = st.segmented_control(
            "Feature Extractor",
            ("ResNet34", "EfficientNet-B0"),
        )


# --- Model Loading ---

if sampling_method == "Pixel Intensity" and backbone == "ResNet34":
    model_path = "models/resnet34-pixel.pth"
elif sampling_method == "Uniform" and backbone == "ResNet34":
    model_path = "models/resnet34-uniform.pth"  # Example
elif sampling_method == "Pixel Intensity" and backbone == "EfficientNet-B0":
    model_path = "models/effnet-pixel.pth"  # Example
elif sampling_method == "Uniform" and backbone == "EfficientNet-B0":
    model_path = "models/effnet-uniform.pth"  # Example


@st.cache_resource
def load_model(path, config):
    try:
        model = resnet34_lstm_model(config)
        model.load_state_dict(
            torch.load(
                path,
                map_location=torch.device(device),
                weights_only=True,
            )
        )
        model = model.to(device)
        model.eval()  # Set model to evaluation mode
        return model
    except FileNotFoundError:
        st.error(f"Model file not found at {path}. Please check the file path.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


c = C()
model = load_model(model_path, c)

val_transform = transforms.Compose(
    [
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


video_file = st.file_uploader(
    "Upload Video File (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"]
)

if video_file is not None and model is not None:
    if st.button("Classify Video"):
        # Save uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmpfile:
            tmpfile.write(video_file.read())
            video_path = tmpfile.name

        indices = []
        try:
            # 1. Get Frame Indices
            if sampling_method == "Pixel Intensity":
                with st.spinner("Calculating pixel intensity... Please wait."):
                    # Ensure video is read at 224x224 for pixel logic
                    vr = VideoReader(video_path, height=224, width=224)
                    indices = _pixel_intensity_sampling(c, vr)
            else:  # Uniform
                with st.spinner("Sampling frames uniformly..."):
                    vr = VideoReader(video_path, height=224, width=224)
                    indices = torch.linspace(
                        0, len(vr) - 1, c.NUM_FRAMES, dtype=torch.float32
                    ).tolist()
                    indices = [int(i) for i in indices]

            # 2. Load frames and run inference
            with st.spinner("Loading frames and running inference..."):
                # vr might be closed or from a different context, reopen if needed
                if "vr" not in locals() or vr.is_closed():
                    vr = VideoReader(video_path, height=224, width=224)

                # Batch-load selected frames
                frames = torch.from_numpy(vr.get_batch(indices).asnumpy()).permute(
                    0, 3, 1, 2
                )  # (T, C, H, W)

                # Apply transforms
                frames = val_transform(frames)

                # Add batch dimension and send to device
                frames_batch = frames.unsqueeze(0).to(device)  # (1, T, C, H, W)

                # Run inference
                with torch.no_grad():
                    outputs = model(frames_batch)
                    _, predicted_idx = torch.max(outputs, 1)
                    predicted_label = CLASS_NAMES[predicted_idx.item()]

            st.success(f"Predicted Event: **{predicted_label}**")

        except Exception as e:
            st.error(f"An error occurred during processing: {e}")
        finally:
            # Clean up the temporary file
            if os.path.exists(video_path):
                os.remove(video_path)
