

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline
from diffusers.utils import export_to_video
from PIL import Image

try:
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    USE_TORCHAO = True
except Exception:
    USE_TORCHAO = False


# Defaults aligned with edit_pipeline/optimization.py
DEFAULT_INPUT_JSON = "/data/binwan/Project/json/i2v_prompt_dataset_zh.json"
DEFAULT_OUTPUT_DIR = "/data/binwan/Project/synthetic_pipeline/videos"
DEFAULT_DATASET_ROOT = "/data/binwan/Project"

DEFAULT_MODEL_CANDIDATES = [
    "/data/binwan/Project/models/Wan2.2-I2V-A14B-Diffusers"
]

DEFAULT_LORA_CANDIDATES = [
    "/data/binwan/Project/models/hub/models--lightx2v--Wan2.2-Lightning/snapshots/18bccf8884ec0a078eed79785eb4ef13ea16ce1e/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
]

# Generation defaults aligned with optimization.py
DEFAULT_SEED = 42
DEFAULT_DURATION_SEC = 5.0
DEFAULT_FPS = 16
DEFAULT_INFERENCE_STEPS = 5
DEFAULT_GUIDANCE_SCALE = 1.0
DEFAULT_NEGATIVE_PROMPT = "oversaturated, overexposed, static shot, blurry details, artifacts"
DEFAULT_LORA_WEIGHT_NAME = "low_noise_model.safetensors"
DEFAULT_LORA_FUSION_SCALE = 5.0
DEFAULT_SCHEDULER_SHIFT = 8.0

# image resize logic aligned with optimization.py
MAX_DIMENSION = 1280
MIN_DIMENSION = 720
DIMENSION_MULTIPLE = 16
SQUARE_SIZE = 720


def choose_existing_path(explicit_path: str, candidates: List[str], path_name: str) -> Optional[str]:
    if explicit_path:
        if os.path.exists(explicit_path):
            return explicit_path
        raise FileNotFoundError(f"{path_name} does not exist: {explicit_path}")
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def process_image_for_video(image: Image.Image) -> Image.Image:
    width, height = image.size
    if width == height:
        return image.resize((SQUARE_SIZE, SQUARE_SIZE), Image.Resampling.LANCZOS)

    aspect_ratio = width / height
    new_width, new_height = float(width), float(height)

    if new_width > MAX_DIMENSION or new_height > MAX_DIMENSION:
        scale = MAX_DIMENSION / new_width if aspect_ratio > 1 else MAX_DIMENSION / new_height
        new_width *= scale
        new_height *= scale

    if new_width < MIN_DIMENSION or new_height < MIN_DIMENSION:
        scale = MIN_DIMENSION / new_height if aspect_ratio > 1 else MIN_DIMENSION / new_width
        new_width *= scale
        new_height *= scale

    final_width = int(round(new_width / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE)
    final_height = int(round(new_height / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE)
    final_width = max(final_width, MIN_DIMENSION if aspect_ratio < 1 else SQUARE_SIZE)
    final_height = max(final_height, MIN_DIMENSION if aspect_ratio > 1 else SQUARE_SIZE)
    return image.resize((final_width, final_height), Image.Resampling.LANCZOS)


def sanitize_filename(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if not name:
        name = "sample"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    name = name.strip("._")
    if not name:
        name = "sample"
    if not name.endswith(".mp4"):
        name = f"{name}.mp4"
    return name


def normalize_rel_path(saved_image_path: str) -> str:
    rel = (saved_image_path or "").strip()
    if rel.startswith("./"):
        rel = rel[2:]
    return rel.lstrip("/")


def resolve_first_frame_path(item: Dict, dataset_root: Optional[Path]) -> Optional[Path]:
    direct_keys = ["first_frame_path", "copied_image_path", "source_image_path", "image_path"]
    for key in direct_keys:
        value = str(item.get(key, "")).strip()
        if value and os.path.exists(value):
            return Path(value)

    saved_rel = normalize_rel_path(str(item.get("saved_image_path", "")))
    if saved_rel:
        rel_path = Path(saved_rel)
        if rel_path.exists():
            return rel_path
        if dataset_root is not None:
            candidate = dataset_root / saved_rel
            if candidate.exists():
                return candidate
    return None


def aligned_num_frames(fps: int, duration_sec: float, explicit_num_frames: int) -> int:
    if explicit_num_frames > 0:
        raw = explicit_num_frames
    else:
        raw = int(duration_sec * fps)
    if raw < 5:
        raw = 5
    if (raw - 1) % 4 == 0:
        return raw
    return ((raw - 1) // 4) * 4 + 1


def maybe_quantize_with_torchao(pipe: WanImageToVideoPipeline) -> None:
    if not USE_TORCHAO:
        print("[Info] torchao not found. Skip quantization.")
        return
    print("[Info] Quantizing text_encoder/transformer with torchao Int8.")
    quantize_(pipe.text_encoder, Int8WeightOnlyConfig())
    quantize_(pipe.transformer, Int8WeightOnlyConfig())
    if hasattr(pipe, "transformer_2") and pipe.transformer_2 is not None:
        quantize_(pipe.transformer_2, Int8WeightOnlyConfig())


def load_pipeline(args: argparse.Namespace) -> Tuple[WanImageToVideoPipeline, str, Optional[str]]:
    model_path = choose_existing_path(args.model_path, DEFAULT_MODEL_CANDIDATES, "model_path")
    if model_path is None:
        raise FileNotFoundError("No usable Wan2.2 I2V model path found.")

    print(f"[Init] Loading base model from: {model_path}")
    pipe = WanImageToVideoPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)

    lora_path = None
    if not args.disable_lora:
        lora_path = choose_existing_path(args.lora_path, DEFAULT_LORA_CANDIDATES, "lora_path")
        if lora_path is None:
            print("[Warn] No usable LoRA path found. Continue without LoRA.")
        else:
            lora_wn = getattr(args, "lora_weight_name", DEFAULT_LORA_WEIGHT_NAME)
            print(f"[Init] Loading LoRA from: {lora_path}  (weight_name={lora_wn})")
            pipe.load_lora_weights(lora_path, weight_name=lora_wn, adapter_name="lightx2v")

            has_transformer_2_lora = False
            if hasattr(pipe, "transformer_2") and pipe.transformer_2 is not None:
                try:
                    pipe.load_lora_weights(
                        lora_path, weight_name=lora_wn, adapter_name="lightx2v_2", load_into_transformer_2=True
                    )
                    has_transformer_2_lora = True
                except Exception as exc:
                    print(f"[Warn] Skip transformer_2 LoRA load: {exc}")

            pipe.fuse_lora(
                adapter_names=["lightx2v"],
                lora_scale=args.lora_fusion_scale,
                components=["transformer"],
            )
            if has_transformer_2_lora:
                pipe.fuse_lora(
                    adapter_names=["lightx2v_2"],
                    lora_scale=1.0,
                    components=["transformer_2"],
                )
            pipe.unload_lora_weights()

    if args.enable_torchao_quant and not args.disable_lora:
        maybe_quantize_with_torchao(pipe)
    elif args.enable_torchao_quant and args.disable_lora:
        maybe_quantize_with_torchao(pipe)

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, shift=args.scheduler_shift
    )
    pipe.enable_model_cpu_offload()
    return pipe, model_path, lora_path


def dump_manifest(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def normalized_action_type(value: object) -> str:
    text = str(value).strip() if value is not None else ""
    return text if text else "__missing_action_type__"


def build_selected_records(
    records: List[Dict],
    start: int,
    max_items: int,
    debug: bool,
    debug_samples_per_action_type: int,
) -> List[Tuple[int, Dict]]:
    indexed = list(enumerate(records[start:], start=start))
    if not debug:
        return indexed[:max_items] if max_items > 0 else indexed

    per_action_type = max(1, int(debug_samples_per_action_type))
    action_type_to_records: Dict[str, List[Tuple[int, Dict]]] = {}
    action_type_order: List[str] = []
    for index, item in indexed:
        action_key = normalized_action_type(item.get("action_type"))
        if action_key not in action_type_to_records:
            action_type_to_records[action_key] = []
            action_type_order.append(action_key)
        action_type_to_records[action_key].append((index, item))

    selected: List[Tuple[int, Dict]] = []
    for action_key in action_type_order:
        selected.extend(action_type_to_records[action_key][:per_action_type])

    if max_items > 0:
        if max_items < len(selected):
            print(
                f"[Debug] max_items={max_items} is smaller than minimum required samples={len(selected)} "
                f"(action_type_count={len(action_type_order)}, per_action_type={per_action_type}); "
                "ignore max_items to keep full action_type coverage."
            )
        elif max_items > len(selected):
            selected_indices = {index for index, _ in selected}
            for index, item in indexed:
                if len(selected) >= max_items:
                    break
                if index in selected_indices:
                    continue
                selected.append((index, item))

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate videos with Wan2.2 using prompts + first frame from synthetic_pipeline vlm_judge JSON."
    )
    parser.add_argument("--input_json", default=DEFAULT_INPUT_JSON)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset_root", default=DEFAULT_DATASET_ROOT)

    parser.add_argument("--model_path", default="")
    parser.add_argument("--lora_path", default="")
    parser.add_argument("--disable_lora", action="store_true")
    parser.add_argument("--lora_weight_name", default=DEFAULT_LORA_WEIGHT_NAME,
                        help="Which .safetensors file to load from LoRA dir (low_noise_model or high_noise_model)")
    parser.add_argument("--lora_fusion_scale", type=float, default=DEFAULT_LORA_FUSION_SCALE)

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--duration_sec", type=float, default=DEFAULT_DURATION_SEC)
    parser.add_argument("--num_frames", type=int, default=0)
    parser.add_argument("--num_inference_steps", type=int, default=DEFAULT_INFERENCE_STEPS)
    parser.add_argument("--guidance_scale", type=float, default=DEFAULT_GUIDANCE_SCALE)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--scheduler_shift", type=float, default=DEFAULT_SCHEDULER_SHIFT)
    parser.add_argument("--enable_torchao_quant", action="store_true")

    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_items", type=int, default=0, help="0 means process all.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Select at least one sample for every action_type before generation.",
    )
    parser.add_argument(
        "--debug_samples_per_action_type",
        type=int,
        default=1,
        help="When --debug is enabled, number of samples per action_type (min 1).",
    )
    args = parser.parse_args()

    input_json = Path(args.input_json)
    output_dir = Path(args.output_dir)
    dataset_root = Path(args.dataset_root) if args.dataset_root else None
    manifest_path = output_dir / "generation_manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_json.exists():
        raise FileNotFoundError(f"input_json not found: {input_json}")

    with open(input_json, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("input_json must be a JSON list.")

    start = max(0, int(args.start_index))
    selected_records = build_selected_records(
        records=records,
        start=start,
        max_items=int(args.max_items),
        debug=bool(args.debug),
        debug_samples_per_action_type=int(args.debug_samples_per_action_type),
    )

    print(f"[Init] input_json={input_json}")
    print(f"[Init] output_dir={output_dir}")
    print(f"[Init] total_records={len(records)}, selected_records={len(selected_records)}")
    if args.debug:
        covered_action_types = {
            normalized_action_type(item.get("action_type")) for _, item in selected_records
        }
        print(
            "[Init] debug mode enabled, selected samples per action_type. "
            f"covered_action_types={len(covered_action_types)}, "
            f"per_action_type={max(1, int(args.debug_samples_per_action_type))}"
        )

    if args.dry_run:
        print("[DryRun] Skip model loading and generation.")
        return

    pipe, resolved_model_path, resolved_lora_path = load_pipeline(args)
    print(f"[Init] resolved_model={resolved_model_path}")
    print(f"[Init] resolved_lora={resolved_lora_path}")

    manifest_rows: List[Dict] = []
    total = len(selected_records)

    for offset, (index, item) in enumerate(selected_records):
        prompt = str(item.get("prompt", "")).strip()
        prompt_id = str(item.get("prompt_id", f"sample_{index:06d}")).strip()
        image_path = resolve_first_frame_path(item, dataset_root)

        safe_name = sanitize_filename(prompt_id)
        out_path = output_dir / safe_name

        row = {
            "index": index,
            "prompt_id": prompt_id,
            "video_id": item.get("video_id"),
            "action_type": item.get("action_type"),
            "input_image_path": str(image_path) if image_path else None,
            "output_video_path": str(out_path),
            "status": "pending",
            "error": None,
        }

        print(f"\n[{offset + 1}/{total}] prompt_id={prompt_id}")
        print(f"  image={row['input_image_path']}")
        print(f"  output={out_path}")

        if out_path.exists() and not args.overwrite:
            row["status"] = "skipped_exists"
            manifest_rows.append(row)
            print("  [Skip] output already exists.")
            continue

        if not prompt:
            row["status"] = "failed"
            row["error"] = "empty_prompt"
            manifest_rows.append(row)
            print("  [Skip] empty prompt.")
            continue

        if image_path is None or not image_path.exists():
            row["status"] = "failed"
            row["error"] = "first_frame_not_found"
            manifest_rows.append(row)
            print("  [Skip] first frame not found.")
            continue

        try:
            start_img = Image.open(image_path).convert("RGB")
            processed_start = process_image_for_video(start_img)
            width, height = processed_start.size

            num_frames = aligned_num_frames(
                fps=args.fps, duration_sec=args.duration_sec, explicit_num_frames=args.num_frames
            )
            generator = torch.Generator(device="cuda").manual_seed(args.seed + index)

            output_frames = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                image=processed_start,
                height=height,
                width=width,
                num_frames=num_frames,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).frames[0]

            export_to_video(output_frames, str(out_path), fps=args.fps)
            row["status"] = "success"
            manifest_rows.append(row)
            print(f"  [OK] saved: {out_path}")

        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            manifest_rows.append(row)
            print(f"  [Error] {exc}")

        if len(manifest_rows) % max(1, args.save_every) == 0:
            dump_manifest(manifest_path, manifest_rows)
            print(f"[Progress] manifest updated: {manifest_path}")

    dump_manifest(manifest_path, manifest_rows)
    success_count = sum(1 for r in manifest_rows if r["status"] == "success")
    skip_count = sum(1 for r in manifest_rows if r["status"] == "skipped_exists")
    fail_count = sum(1 for r in manifest_rows if r["status"] == "failed")

    print("\n[Done] video generation finished.")
    print(f"[Done] success={success_count}, skipped={skip_count}, failed={fail_count}")
    print(f"[Done] manifest={manifest_path}")
    print(f"[Done] videos_dir={output_dir}")


if __name__ == "__main__":
    main()