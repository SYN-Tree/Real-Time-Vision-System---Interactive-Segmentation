"""
Example usage commands:

# Run baseline inference
python run_inference.py --input samples/input.mp4 --output samples/out_baseline.mp4

# Run refined inference (with temporal refinement model)
python run_inference.py --input samples/input.mp4 --output samples/out_refined.mp4 \
    --use-refinement --refinement-weights refiner.pth
"""

# End of scaffold
if __name__ == "__main__":
    print(
        "Interactive Segmentation project scaffold created successfully.\n"
        "Follow README.md for setup instructions and example usage."
    )
