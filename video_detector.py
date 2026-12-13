"""
AI Video Detection module for TruthLens AI.
Extracts evenly spaced frames from uploaded videos using OpenCV and evaluates
each frame with the pretrained ImageAIDetector model (Smogy/SMOGY-Ai-images-detector).
Aggregates frame predictions into an overall video authenticity verdict and
produces frame-by-frame analysis data.
"""

import base64
import io
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from image_detector import DISCLAIMER_TEXT, ImageAIDetector, image_detector


def _format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.d for display."""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


def _encode_frame_thumbnail(pil_img: Image.Image, max_width: int = 200) -> str:
    """Encode a compact JPEG data URL for UI frame-by-frame display."""
    thumb = pil_img.copy()
    if thumb.width > max_width:
        ratio = max_width / float(thumb.width)
        new_h = max(1, int(thumb.height * ratio))
        thumb = thumb.resize((max_width, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class VideoAIDetector:
    """Frame-extraction and neural aggregation analyzer for videos."""

    def __init__(self, frame_detector: ImageAIDetector, max_frames: int = 10) -> None:
        self.frame_detector = frame_detector
        self.max_frames = max_frames

    def analyze_video(self, file_path: str) -> dict[str, Any]:
        """
        Extract evenly distributed frames from a video and classify each frame
        using the pretrained AI image detection model.
        """
        start_time = time.perf_counter()
        self.frame_detector.ensure_loaded()

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise ValueError("Unable to open video file. The format or codec may be unsupported or corrupted.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            extracted: list[tuple[int, float, Image.Image]] = []

            if total_frames > 0:
                sample_count = min(self.max_frames, total_frames)
                if sample_count == 1:
                    target_indices = [0]
                else:
                    target_indices = sorted(
                        set(
                            int(round(i * (total_frames - 1) / (sample_count - 1)))
                            for i in range(sample_count)
                        )
                    )

                for frame_idx in target_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        continue
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    ts_sec = (frame_idx / fps) if fps > 0 else 0.0
                    extracted.append((frame_idx, ts_sec, pil_img))
            else:
                # Fallback sequential scan when container metadata lacks frame count
                idx = 0
                step = 15
                while len(extracted) < self.max_frames:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    if idx % step == 0:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(frame_rgb)
                        ts_sec = (idx / fps) if fps > 0 else float(len(extracted))
                        extracted.append((idx, ts_sec, pil_img))
                    idx += 1
                total_frames = idx
        finally:
            cap.release()

        if not extracted:
            raise ValueError("No readable video frames could be extracted from the uploaded file.")

        duration_sec = round((total_frames / fps), 2) if fps > 0 and total_frames > 0 else 0.0

        pil_frames = [item[2] for item in extracted]
        predictions = self.frame_detector.predict_pil_batch(pil_frames)

        frame_results = []
        ai_probs = []
        human_probs = []
        ai_flagged_count = 0
        real_flagged_count = 0

        for (frame_idx, ts_sec, pil_img), pred in zip(extracted, predictions):
            ai_p = pred["ai_prob"]
            human_p = pred["human_prob"]
            ai_probs.append(ai_p)
            human_probs.append(human_p)

            if ai_p >= 0.70:
                frame_verdict = "AI Generated"
                frame_conf = round(ai_p * 100, 2)
                ai_flagged_count += 1
            elif human_p >= 0.70:
                frame_verdict = "Real / Original"
                frame_conf = round(human_p * 100, 2)
                real_flagged_count += 1
            else:
                frame_verdict = "Uncertain"
                frame_conf = round(max(ai_p, human_p) * 100, 2)

            frame_results.append(
                {
                    "sample_number": len(frame_results) + 1,
                    "frame_index": frame_idx,
                    "timestamp_seconds": round(ts_sec, 2),
                    "timestamp_formatted": _format_timestamp(ts_sec),
                    "verdict": frame_verdict,
                    "confidence": frame_conf,
                    "ai_probability": round(ai_p * 100, 2),
                    "real_probability": round(human_p * 100, 2),
                    "thumbnail": _encode_frame_thumbnail(pil_img),
                }
            )

        num_analyzed = len(frame_results)
        mean_ai = float(np.mean(ai_probs))
        mean_human = float(np.mean(human_probs))
        std_ai = float(np.std(ai_probs))
        ai_ratio = ai_flagged_count / num_analyzed
        real_ratio = real_flagged_count / num_analyzed

        # Aggregate frame predictions into a video-level authenticity verdict
        if mean_ai >= 0.70 or (ai_ratio >= 0.65 and mean_ai >= 0.60):
            verdict = "AI Generated"
            confidence = round(mean_ai * 100, 2)
            summary_reason = (
                f"{ai_flagged_count} of {num_analyzed} sampled frames scored strongly synthetic "
                f"(mean AI probability {confidence}%)."
            )
        elif mean_human >= 0.70 and ai_flagged_count == 0:
            verdict = "Real / Original"
            confidence = round(mean_human * 100, 2)
            summary_reason = (
                f"All {num_analyzed} sampled frames were consistent with authentic footage "
                f"(mean Real probability {confidence}%)."
            )
        elif (ai_flagged_count > 0 and real_flagged_count > 0) or (
            0.15 <= ai_ratio < 0.65
        ) or (std_ai >= 0.25 and max(ai_probs) >= 0.70):
            verdict = "Possibly Manipulated"
            confidence = round(max(mean_ai, mean_human, max(ai_probs)) * 100, 2)
            summary_reason = (
                f"Mixed signals across frames ({ai_flagged_count} AI-flagged, {real_flagged_count} real-flagged "
                f"out of {num_analyzed}), which may indicate spliced clips or localized deepfake manipulation."
            )
        else:
            verdict = "Uncertain"
            confidence = round(max(mean_ai, mean_human) * 100, 2)
            summary_reason = (
                "Average frame probabilities did not cross the 70% threshold for a decisive "
                "AI or Real classification, so the video is marked Uncertain."
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return {
            "verdict": verdict,
            "confidence": confidence,
            "ai_probability": round(mean_ai * 100, 2),
            "real_probability": round(mean_human * 100, 2),
            "model_name": self.frame_detector.model_id,
            "analysis_details": {
                "summary": summary_reason,
                "resolution": f"{width} x {height}" if width and height else "Unknown",
                "width": width,
                "height": height,
                "fps": round(fps, 2) if fps else 0.0,
                "total_frames": total_frames,
                "duration_seconds": duration_sec,
                "frames_analyzed": num_analyzed,
                "ai_flagged_frames": ai_flagged_count,
                "real_flagged_frames": real_flagged_count,
                "frame_score_std_percent": round(std_ai * 100, 2),
                "processing_time_ms": elapsed_ms,
                "frames": frame_results,
                "disclaimer": DISCLAIMER_TEXT,
            },
        }


video_detector = VideoAIDetector(image_detector, max_frames=10)
