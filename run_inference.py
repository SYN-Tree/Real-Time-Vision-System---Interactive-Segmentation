"""
Command-line script to run the full pipeline on a video file and write an output video.
"""

import argparse
from src.pipeline import SegmentationPipeline


def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Run real-time interactive segmentation pipeline.")
    p.add_argument('--input', required=True, help='Path to input video file')
    p.add_argument('--output', required=True, help='Path to save output video file')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='Device to use')
    p.add_argument('--use-refinement', action='store_true', help='Enable temporal refinement model')
    p.add_argument('--refinement-weights', default=None, help='Path to refinement model weights (optional)')
    p.add_argument('--debug', action='store_true', help='Print performance debug info')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    pipeline = SegmentationPipeline(
        device=args.device,
        use_refinement=args.use_refinement,
        refinement_weights=args.refinement_weights
    )

    pipeline.process_video(args.input, args.output, debug=args.debug)
