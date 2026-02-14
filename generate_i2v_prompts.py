import os
import json
import yaml
import argparse
import re
import pandas as pd
import shutil
from PIL import Image
from tqdm import tqdm
from vllm import LLM, SamplingParams
import torch

# ===================== Prompt Templates =====================

# Qwen2/3-VL Standard Image Placeholder
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

SYSTEM_PROMPT = """You are an expert director and cinematographer for video generation.
Your task is to analyze the given image and determine if it is suitable for I2V (Image-to-Video) generation based on high standards.
If suitable, you must design a specific camera movement or object interaction prompt.

Our I2V tasks include:
1. Looking Up, Down, Left, or Right.
2. Focus interaction (Focus on near object to create depth, or focus on far background).
3. Tracking a moving object or fixating on a static object to keep it centered.

SUITABILITY CRITERIA (Must Meet All):
1. **Quality**: The image must be clear and bright. (Most Important)
2. **Composition**: Objects at the boundaries should be incomplete (implying a continuous world beyond the frame) OR it should be easy to infer the surroundings.
3. **Subject**: The image must have either:
   - A large moving or flying object.
   - OR an object suitable for placing in the center.

INSTRUCTIONS:
1. Analyze the image quality and content.
2. Determine if it meets the suitability criteria.
3. If suitable:
   - Describe the scene content.
   - Choose the MOST appropriate interaction action (Camera movement or Focus/Track).
   - Describe the expected result after the interaction.
   - Construct a final prompt string: "[Scene Description], [Interaction Action], [Expected Result]"
4. If not suitable, explain why.

Output JSON format ONLY:
{
    "is_suitable": true/false,
    "quality_reasoning": "Explanation of clarity, lighting, and composition...",
    "content_analysis": "Description of objects and movement potential...",
    "chosen_action": "e.g., 'Pan Right', 'Focus on Foreground', 'Track Car'",
    "final_prompt": "The detailed prompt string for video generation...",
    "final_prompt_zh": "Translated prompt in Chinese (optional but preferred if model supports)"
}
"""

USER_PROMPT_TEMPLATE = f"""<|user|>
{IMAGE_PLACEHOLDER}
Analyze this image for I2V generation suitability according to the system rules.
Provide the output in strict JSON format.
<|assistant|>
"""

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def extract_json(text):
    try:
        # Try finding JSON block
        match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        
        # Try finding raw JSON object
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
            
    except Exception as e:
        pass
    return None

def main():
    parser = argparse.ArgumentParser(description="Generate I2V Prompts using Qwen-VL")
    parser.add_argument("--config", default="synthetic_pipeline/config.yaml", help="Path to config file")
    args = parser.parse_args()

    # 1. Load Config
    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        return
    
    cfg = load_config(args.config)
    paths_cfg = cfg.get('paths', {})
    model_cfg = cfg.get('model', {})
    
    input_csv = paths_cfg.get('input_csv')
    dataset_root = paths_cfg.get('dataset_root')
    output_json_dir = paths_cfg.get('output_json_dir')
    output_image_dir = paths_cfg.get('output_image_dir')
    output_json_name = paths_cfg.get('output_json_name', 'i2v_prompts.json')
    
    model_path = model_cfg.get('path')

    # 2. Setup Directories
    os.makedirs(output_json_dir, exist_ok=True)
    os.makedirs(output_image_dir, exist_ok=True)

    # 3. Load CSV
    print(f"Loading CSV from: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"Found {len(df)} rows.")

    # 4. Initialize VLLM
    print(f"Initializing Model: {model_path}")
    available_gpus = torch.cuda.device_count()
    # Default to 1 GPU if not specified, usually standard for 30B unless tensor parallel needed
    tp_size = available_gpus # Use all available GPUs for 30B model usually requires TP
    
    llm = LLM(
        model=model_path,
        limit_mm_per_prompt={"image": 1},
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=8192
    )
    
    sampling_params = SamplingParams(temperature=0.7, max_tokens=1024)

    # 5. Prepare Inputs
    batch_inputs = []
    metadata_list = []
    
    print("Preparing inputs...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        rel_path = row.get('saved_image_path', '')
        if not rel_path:
            continue
            
        # Clean path (handle ./ if present)
        if rel_path.startswith("./"):
            rel_path = rel_path[2:]
            
        full_img_path = os.path.join(dataset_root, rel_path)
        
        if not os.path.exists(full_img_path):
            # Try without cleaning ./ or check strict path joining
            full_img_path_alt = os.path.join(dataset_root, row.get('saved_image_path', ''))
            if os.path.exists(full_img_path_alt):
                full_img_path = full_img_path_alt
            else:
                # print(f"Warning: Image not found {full_img_path}")
                continue
        
        try:
            # We load the image to pass to VLLM
            image = Image.open(full_img_path).convert("RGB")
            
            # Construct Prompt
            # Combine System Prompt and User Prompt logic if needed, 
            # but Qwen usually expects <|im_start|>system... for system prompts if chat template is used.
            # Here we use the raw format similar to vlm_judge.py
            
            prompt_text = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n{USER_PROMPT_TEMPLATE}"
            
            batch_inputs.append({
                "prompt": prompt_text,
                "multi_modal_data": {"image": image}
            })
            
            metadata_list.append({
                "original_row": row.to_dict(),
                "original_image_path": full_img_path,
                "filename": os.path.basename(full_img_path)
            })
            
        except Exception as e:
            print(f"Error preparing image {full_img_path}: {e}")

    # 6. Run Inference
    print(f"Running inference on {len(batch_inputs)} items...")
    if len(batch_inputs) > 0:
        outputs = llm.generate(batch_inputs, sampling_params)
    else:
        print("No valid inputs found.")
        return

    # 7. Process Outputs & Save
    final_dataset = []
    
    print("Processing results...")
    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        json_result = extract_json(generated_text)
        
        meta = metadata_list[i]
        
        if json_result and json_result.get('is_suitable') is True:
            # Prepare for saving
            src_path = meta['original_image_path']
            filename = meta['filename']
            dst_path = os.path.join(output_image_dir, filename)
            
            # Copy Image
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"Error copying file {src_path}: {e}")
                continue
            
            # Construct Entry
            entry = {
                "image_path": dst_path,
                "prompt": json_result.get('final_prompt', ''),
                "prompt_zh": json_result.get('final_prompt_zh', ''),
                "action": json_result.get('chosen_action', ''),
                "quality_reasoning": json_result.get('quality_reasoning', ''),
                "metadata": meta['original_row']
            }
            final_dataset.append(entry)
    
    # 8. Write Output JSON
    output_json_path = os.path.join(output_json_dir, output_json_name)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=4, ensure_ascii=False)
        
    print(f"Processing Complete.")
    print(f"Total processed: {len(outputs)}")
    print(f"Total suitable: {len(final_dataset)}")
    print(f"Results saved to: {output_json_path}")
    print(f"Images saved to: {output_image_dir}")

if __name__ == "__main__":
    main()
