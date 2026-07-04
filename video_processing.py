# ============================================================
# WLASL Video Processing Utilities
# ============================================================

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ============================================================
# Frame Index Sampling
# ============================================================

def sample_frame_indices(frame_start, frame_end, sequence_length=16):
    """
    Uniformly sample frame indices between frame_start and frame_end.

    Parameters:
    - frame_start: first frame index
    - frame_end: last frame index
    - sequence_length: number of frames to sample

    Returns:
    - list of sampled frame indices
    """

    # Create evenly spaced frame indices
    frame_indices = np.linspace(
        frame_start,
        frame_end,
        sequence_length
    ).astype(int)

    return frame_indices.tolist()


# ============================================================
# Video Frame Extraction
# ============================================================

def extract_sampled_frames(
    video_path,
    frame_start,
    frame_end,
    sequence_length=16,
    image_size=224
):
    """
    Extract a fixed number of uniformly sampled frames from a video.

    Parameters:
    - video_path: path to video file
    - frame_start: first frame index to use
    - frame_end: last frame index to use
    - sequence_length: number of frames to sample
    - image_size: output image height/width

    Returns:
    - list of PIL images
    """

    video_path = Path(video_path)

    # Open video file
    video_capture = cv2.VideoCapture(str(video_path))

    # Raise error if video cannot be opened
    if not video_capture.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    # Get total number of frames in video
    total_frames = int(
        video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    # If frame_end is invalid, use the last available frame
    if frame_end == -1 or frame_end >= total_frames:
        frame_end = total_frames - 1

    # Make sure frame_start is valid
    frame_start = max(0, int(frame_start))

    # Make sure frame_end is after frame_start
    frame_end = max(frame_start, int(frame_end))

    # Sample frame indices
    sampled_indices = sample_frame_indices(
        frame_start=frame_start,
        frame_end=frame_end,
        sequence_length=sequence_length
    )

    extracted_frames = []

    for frame_index in sampled_indices:

        # Move video reader to selected frame
        video_capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        # Read frame
        success, frame = video_capture.read()

        # If frame read fails, use blank fallback frame
        if not success or frame is None:
            frame = np.zeros(
                (image_size, image_size, 3),
                dtype=np.uint8
            )
        else:
            # Convert BGR OpenCV frame to RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Resize frame
            frame = cv2.resize(
                frame,
                (image_size, image_size)
            )

        # Convert numpy array to PIL image
        pil_frame = Image.fromarray(frame)

        extracted_frames.append(pil_frame)

    # Release video file
    video_capture.release()

    return extracted_frames


# ============================================================
# Save Extracted Frame Sequence
# ============================================================

def save_frame_sequence(frames, output_dir, video_id):
    """
    Save extracted frame sequence as image files.

    Parameters:
    - frames: list of PIL images
    - output_dir: root output directory
    - video_id: unique video ID

    Returns:
    - saved sequence directory path
    """

    output_dir = Path(output_dir)

    sequence_dir = output_dir / str(video_id)

    sequence_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for index, frame in enumerate(frames):

        frame_filename = f"frame_{index:03d}.jpg"

        frame_path = sequence_dir / frame_filename

        frame.save(frame_path)

    return sequence_dir