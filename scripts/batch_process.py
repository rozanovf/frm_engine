import argparse
from core.face_processor import FaceProcessor
import json
import os

def process_directory(input_dir, output_dir, config):
    processor = FaceProcessor(config)
    all_results = {}
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(root, file)
                results = processor.process_image(path)
                all_results[path] = results
                # ... (логика отрисовки и сохранения изображений с рамками)
    with open(f'{output_dir}/report.json', 'w') as f:
        json.dump(all_results, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='./data/output')
    args = parser.parse_args()
    process_directory(args.input, args.output)