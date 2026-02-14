import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional



ALLOWED_ACTIONS = {
    "look_up",
    "look_down",
    "look_left",
    "look_right",
    "approach_focus",
}

ACTION_ALIASES = {
    "look_up": "look_up",
    "up": "look_up",
    "向上看": "look_up",
    "抬头": "look_up",
    "look_down": "look_down",
    "down": "look_down",
    "向下看": "look_down",
    "低头": "look_down",
    "look_left": "look_left",
    "left": "look_left",
    "向左看": "look_left",
    "向左转头": "look_left",
    "look_right": "look_right",
    "right": "look_right",
    "向右看": "look_right",
    "向右转头": "look_right",
    "approach_focus": "approach_focus",
    "focus_near": "approach_focus",
    "move_close_focus": "approach_focus",
    "靠近注视": "approach_focus",
    "近景对焦": "approach_focus",
}


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_rel_path(path_text: str) -> str:
    rel = safe_text(path_text)
    if rel.startswith("./"):
        rel = rel[2:]
    return rel.lstrip("/")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_json_block(text: str) -> Optional[Any]:
    text = safe_text(text)
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    patterns = [
        r"```json\s*(\{.*?\})\s*```",
        r"```json\s*(\[.*?\])\s*```",
        r"(\{.*\})",
        r"(\[.*\])",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.DOTALL)
        if not m:
            continue
        frag = m.group(1)
        try:
            return json.loads(frag)
        except Exception:
            continue
    return None


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def to_score_0_10(value: Any) -> Optional[float]:
    try:
        score = float(value)
    except Exception:
        return None
    if score < 0:
        return 0.0
    if score > 10:
        return 10.0
    return score


def normalize_action(action_raw: Any) -> str:
    raw = safe_text(action_raw)
    if not raw:
        return ""

    lower = raw.lower()
    if lower in ACTION_ALIASES:
        return ACTION_ALIASES[lower]
    if raw in ACTION_ALIASES:
        return ACTION_ALIASES[raw]

    if "up" in lower or "上" in raw:
        return "look_up"
    if "down" in lower or "下" in raw:
        return "look_down"
    if "left" in lower or "左" in raw:
        return "look_left"
    if "right" in lower or "右" in raw:
        return "look_right"
    if "approach" in lower or "near" in lower or "靠近" in raw or "近" in raw:
        return "approach_focus"
    return ""


def default_action_text(action_type: str, lang: str) -> str:
    zh_map = {
        "look_up": "抬头并向上旋转视角，观察上方区域",
        "look_down": "低头并向下旋转视角，观察地面与近下方区域",
        "look_left": "向左转头，平滑地把视角转向左侧",
        "look_right": "向右转头，平滑地把视角转向右侧",
        "approach_focus": "镜头轻微靠近并注视近处主体，突出近景主体",
    }
    en_map = {
        "look_up": "raise the head and rotate the camera upward to reveal upper regions",
        "look_down": "lower the head and rotate the camera downward toward lower regions",
        "look_left": "turn the head left and smoothly yaw the camera to the left",
        "look_right": "turn the head right and smoothly yaw the camera to the right",
        "approach_focus": "move slightly closer and focus attention on a near foreground subject",
    }
    return (en_map if lang == "en" else zh_map).get(action_type, "")


def default_expected_text(action_type: str, lang: str) -> str:
    zh_map = {
        "look_up": "上方结构逐渐进入画面，下方元素相对退出，空间关系自然变化",
        "look_down": "地面与下方细节逐渐清晰，上方背景相对减少，构图重心下移",
        "look_left": "左侧物体逐步进入中心，右侧元素相对移出，视角过渡自然",
        "look_right": "右侧物体逐步进入中心，左侧元素相对移出，视角过渡自然",
        "approach_focus": "近处主体更大更清晰，背景层次被拉开并产生明显景深",
    }
    en_map = {
        "look_up": "upper structures enter the frame while lower elements recede with natural spatial change",
        "look_down": "ground-level details become clearer and the frame emphasis shifts downward",
        "look_left": "left-side objects move toward center while right-side elements slide out naturally",
        "look_right": "right-side objects move toward center while left-side elements slide out naturally",
        "approach_focus": "the near subject appears larger and sharper while background layers separate with depth",
    }
    return (en_map if lang == "en" else zh_map).get(action_type, "")


def compose_prompt(scene_desc: str, action_text: str, expected_text: str, lang: str) -> str:
    scene_desc = safe_text(scene_desc)
    action_text = safe_text(action_text)
    expected_text = safe_text(expected_text)

    base_scene = scene_desc or "a clear and well-lit scene with identifiable foreground and background"
    return (
        f"A realistic POV shot in {base_scene}. "
        f"The camera {action_text}. "
        f"As the camera moves, {expected_text}. "
        "High resolution, realistic lighting."
    )


def normalize_action_list(raw_actions: Any, max_prompts: int) -> List[str]:
    if isinstance(raw_actions, str):
        candidates = [x.strip() for x in re.split(r"[,;/|，、\\s]+", raw_actions) if x.strip()]
    elif isinstance(raw_actions, list):
        candidates = raw_actions
    else:
        candidates = []

    normalized: List[str] = []
    seen = set()
    for item in candidates:
        action = normalize_action(item)
        if action in ALLOWED_ACTIONS and action not in seen:
            normalized.append(action)
            seen.add(action)
        if len(normalized) >= max_prompts:
            break
    return normalized


def build_quality_instruction(lang: str, max_prompts: int, caption: str) -> str:
    caption = safe_text(caption)

    if lang == "en":
        return f"""
You are an i2v (image-to-video) image quality and viewpoint direction judge.

Goal:
1. Judge image quality first.
2. For high-quality images, determine the current camera tilt, then decide which directions the camera could naturally turn to reveal NEW, UNSEEN content.

Quality criteria:
- sharp and clear image
- bright and usable lighting
- not severely blurred, over/under exposed, noisy

Step-by-step viewpoint analysis:

**Step A: Determine current camera vertical tilt.**
Classify the camera's vertical angle as one of:
- "looking_down": the camera is tilted downward (e.g. looking at a table, floor, hands, objects below — common in first-person/egocentric views)
- "level": the camera is roughly horizontal
- "looking_up": the camera is tilted upward (e.g. looking at sky, ceiling, upper walls)

**Step B: Based on the tilt from Step A, decide vertical actions.**

CRITICAL RULES — read carefully:
- If the camera is "looking_down" or heavily tilted downward:
  → DO recommend look_up (tilting up would reveal new unseen content above: sky, ceiling, upper walls, shelves, etc.)
  → Do NOT recommend look_down (the view is already showing downward content; tilting down further reveals nothing new)
- If the camera is "looking_up" or heavily tilted upward:
  → DO recommend look_down (tilting down would reveal new unseen content below: ground, floor, objects, etc.)
  → Do NOT recommend look_up (the view is already showing upward content)
- If the camera is "level":
  → Both look_up and look_down are possible if there is meaningful content in those directions

**Step C: Decide horizontal and approach actions.**
- look_left: the scene's spatial layout suggests meaningful unseen content extends to the left
- look_right: the scene's spatial layout suggests meaningful unseen content extends to the right
- approach_focus: there is a clear foreground subject that would benefit from moving closer

The core principle: recommend directions that reveal NEW content not currently visible. Do NOT recommend a direction where the camera is already pointing.

Select 1 to {max_prompts} directions. Each must be unique.

Allowed action_type enum ONLY:
- look_up
- look_down
- look_left
- look_right
- approach_focus

Output JSON only:
{{
  "quality_pass": true or false,
  "quality_score": 0-10,
  "quality_reasons": ["..."],
  "current_vertical_tilt": "looking_down" or "level" or "looking_up",
  "suitable": true or false,
  "suitability_reasons": ["based on the current tilt and scene layout, why these directions reveal new content"],
  "recommended_actions": ["1 to {max_prompts} action_type values, unique"]
}}

If quality_pass=false or suitable=false, recommended_actions must be [].

Reference caption (secondary only):
{caption}
""".strip()

    return f"""
你是 i2v（image-to-video）图像质量与视角方向判断助手。

目标：
1. 先判断画面质量。
2. 对质量高的图片，先判断当前相机的俯仰角度，再决定镜头应该朝哪些方向转动以展示新的、当前看不到的内容。

质量标准：
- 画面清晰锐利
- 光线明亮可用
- 不能严重模糊、曝光异常、噪点严重

分步视角分析：

**步骤 A：判断当前相机的垂直俯仰角度。**
将相机的垂直角度分类为：
- "looking_down"（朝下）：相机向下倾斜（如俯视桌面、地面、手部操作、脚下物体 —— 第一人称/自我中心视角常见）
- "level"（水平）：相机大致水平
- "looking_up"（朝上）：相机向上倾斜（如仰视天空、天花板、高处墙壁）

**步骤 B：根据步骤 A 的俯仰判断，决定垂直方向动作。**

关键规则 — 请务必严格遵守：
- 如果相机"朝下"或明显向下倾斜（如俯视桌面、手部操作等）：
  → 应该推荐 look_up（向上看可以展示当前看不到的上方内容：天空、天花板、墙壁上方、货架等）
  → 禁止推荐 look_down（画面已经在展示向下的内容，继续向下看不会带来新信息）
- 如果相机"朝上"或明显向上倾斜：
  → 应该推荐 look_down（向下看可以展示当前看不到的下方内容：地面、物体等）
  → 禁止推荐 look_up（画面已经在展示向上的内容）
- 如果相机"水平"：
  → look_up 和 look_down 都可以推荐（如果相应方向有有意义的内容）

**步骤 C：决定水平方向和靠近动作。**
- look_left：场景的空间布局表明左侧有当前看不到的有意义内容
- look_right：场景的空间布局表明右侧有当前看不到的有意义内容
- approach_focus：画面中有明确的前景主体，靠近它能获得更好的细节

核心原则：推荐能够展示当前画面中看不到的新内容的方向。不要推荐相机已经在指向的方向。

从当前视角出发，选择 1 到 {max_prompts} 个方向，每个方向不重复。

action_type 只能从以下枚举选择：
- look_up
- look_down
- look_left
- look_right
- approach_focus（靠近并注视近处主体）

只输出 JSON：
{{
  "quality_pass": true 或 false,
  "quality_score": 0-10,
  "quality_reasons": ["..."],
  "current_vertical_tilt": "looking_down" 或 "level" 或 "looking_up",
  "suitable": true 或 false,
  "suitability_reasons": ["基于当前俯仰角度和场景布局，为什么这些方向能展示新内容"],
  "recommended_actions": ["1 到 {max_prompts} 个动作枚举值，互不重复"]
}}

如果质量不通过或不适合，recommended_actions 必须为 []。

参考描述（仅作辅助）：
{caption}
""".strip()


def build_prompt_instruction(lang: str, max_prompts: int, caption: str, recommended_actions: List[str]) -> str:
    caption = safe_text(caption)
    action_list = recommended_actions if recommended_actions else sorted(ALLOWED_ACTIONS)
    action_text = ", ".join(action_list)

    example_prompt = (
        "A realistic POV shot inside a garage. The camera rotates smoothly to the right. "
        "The video starts focused on a white wall with a person's shadow and a yellow kayak "
        "hanging from the ceiling on the left, and storage shelves filled with colorful bins "
        "in the back. As the camera pans right, the view reveals more of the silver car parked "
        "on the right side, showing its side profile and windows, while the cluttered shelves "
        "move to the left side of the frame. High resolution, realistic lighting."
    )

    if lang == "en":
        return f"""
You are an i2v prompt writer.

Generate 1 to {max_prompts} prompts using only these action types:
{action_text}

Requirements:
- Each action_type must be unique.
- For each prompt item include:
  - action_type
  - scene_description
  - interaction_action
  - expected_result
  - final_prompt

final_prompt MUST follow this structure (study the example carefully):
1. "A realistic POV shot [location/setting]." — establish the scene.
2. "The camera [action description]." — describe the camera movement.
3. "The video starts focused on [initial view details]." — describe what is visible in the starting frame.
4. "As the camera [movement], the view reveals [new elements entering the frame], while [old elements exiting or shifting]." — describe the transition and what changes.
5. "High resolution, realistic lighting." — quality suffix.

Example final_prompt (look_right):
"{example_prompt}"

Key points:
- Describe CONCRETE objects, colors, textures, spatial positions — not abstract concepts.
- Describe what ENTERS and what EXITS the frame during camera movement.
- Keep it as one natural paragraph, no bullet points.

Return JSON only:
{{
  "prompts": [
    {{
      "action_type": "one enum value",
      "scene_description": "...",
      "interaction_action": "...",
      "expected_result": "...",
      "final_prompt": "..."
    }}
  ]
}}

Reference caption:
{caption}
""".strip()

    return f"""
你是 i2v 提示词生成助手。

请只使用以下动作类型生成 1 到 {max_prompts} 条提示词：
{action_text}

要求：
- 每条 action_type 不能重复。
- 每条提示词必须包含：
  - action_type
  - scene_description
  - interaction_action
  - expected_result
  - final_prompt

final_prompt 必须严格遵循以下结构（请仔细研究范例）：
1. "A realistic POV shot [场所/环境]." — 建立场景。
2. "The camera [运镜描述]." — 描述镜头运动。
3. "The video starts focused on [初始画面细节]." — 描述起始帧中可见的内容。
4. "As the camera [运动], the view reveals [新进入画面的元素], while [离开或偏移的旧元素]." — 描述过渡和画面变化。
5. "High resolution, realistic lighting." — 质量后缀。

范例 final_prompt（look_right）：
"{example_prompt}"

关键要求：
- 描述具体的物体、颜色、纹理、空间位置，而非抽象概念。
- 必须描述镜头运动过程中什么进入画面、什么离开画面。
- 保持为一段自然的英文段落，不要使用列表或分点。
- final_prompt 必须用英文书写。

只输出 JSON：
{{
  "prompts": [
    {{
      "action_type": "枚举值",
      "scene_description": "...",
      "interaction_action": "...",
      "expected_result": "...",
      "final_prompt": "..."
    }}
  ]
}}

参考描述：
{caption}
""".strip()


def enforce_tilt_action_consistency(tilt: str, actions: List[str]) -> List[str]:
    """Remove actions that contradict the detected vertical tilt, and add
    the correct vertical action if missing and the tilt is clear."""
    corrected = list(actions)

    if tilt == "looking_down":
        # Camera already points down → remove look_down, ensure look_up
        if "look_down" in corrected:
            corrected.remove("look_down")
        if "look_up" not in corrected:
            corrected.append("look_up")
    elif tilt == "looking_up":
        # Camera already points up → remove look_up, ensure look_down
        if "look_up" in corrected:
            corrected.remove("look_up")
        if "look_down" not in corrected:
            corrected.append("look_down")

    return corrected


def parse_quality_result(raw_text: str, max_prompts: int) -> Dict[str, Any]:
    parsed = extract_json_block(raw_text)
    if not isinstance(parsed, dict):
        return {
            "quality_pass": False,
            "quality_score": None,
            "quality_reasons": ["json_parse_failed"],
            "current_vertical_tilt": "",
            "suitable": False,
            "suitability_reasons": ["json_parse_failed"],
            "recommended_actions": [],
            "raw": safe_text(raw_text),
        }

    quality_pass = to_bool(parsed.get("quality_pass", False))
    quality_score = to_score_0_10(parsed.get("quality_score"))
    quality_reasons = parsed.get("quality_reasons", [])
    if not isinstance(quality_reasons, list):
        quality_reasons = [safe_text(quality_reasons)] if safe_text(quality_reasons) else []

    current_vertical_tilt = safe_text(parsed.get("current_vertical_tilt", "")).lower()
    if current_vertical_tilt not in {"looking_down", "level", "looking_up"}:
        current_vertical_tilt = ""

    suitable = to_bool(parsed.get("suitable", False))
    suitability_reasons = parsed.get("suitability_reasons", [])
    if not isinstance(suitability_reasons, list):
        suitability_reasons = [safe_text(suitability_reasons)] if safe_text(suitability_reasons) else []
    recommended_actions = normalize_action_list(parsed.get("recommended_actions", []), max_prompts)

    if not quality_pass:
        recommended_actions = []
    if not suitable:
        recommended_actions = []

    # Post-hoc consistency: enforce tilt ↔ vertical action coherence
    if current_vertical_tilt and recommended_actions:
        recommended_actions = enforce_tilt_action_consistency(current_vertical_tilt, recommended_actions)
        # Re-cap to max_prompts after possible addition
        recommended_actions = recommended_actions[:max_prompts]

    return {
        "quality_pass": quality_pass,
        "quality_score": quality_score,
        "quality_reasons": quality_reasons,
        "current_vertical_tilt": current_vertical_tilt,
        "suitable": suitable,
        "suitability_reasons": suitability_reasons,
        "recommended_actions": recommended_actions,
        "raw": safe_text(raw_text),
    }


def parse_prompt_result(
    raw_text: str,
    caption: str,
    lang: str,
    max_prompts: int,
    preferred_actions: List[str],
) -> List[Dict[str, str]]:
    parsed = extract_json_block(raw_text)

    if isinstance(parsed, dict):
        prompt_items = parsed.get("prompts", [])
    elif isinstance(parsed, list):
        prompt_items = parsed
    else:
        prompt_items = []

    if not isinstance(prompt_items, list):
        prompt_items = []

    preferred_set = set(preferred_actions) if preferred_actions else set()
    normalized_prompts: List[Dict[str, str]] = []
    used_actions = set()

    for item in prompt_items:
        if not isinstance(item, dict):
            continue

        action_type = normalize_action(item.get("action_type"))
        if action_type not in ALLOWED_ACTIONS:
            continue
        if preferred_set and action_type not in preferred_set:
            continue
        if action_type in used_actions:
            continue

        scene_description = safe_text(item.get("scene_description")) or safe_text(caption)
        interaction_action = safe_text(item.get("interaction_action")) or default_action_text(action_type, lang)
        expected_result = safe_text(item.get("expected_result")) or default_expected_text(action_type, lang)
        final_prompt = safe_text(item.get("final_prompt"))
        if not final_prompt:
            final_prompt = compose_prompt(scene_description, interaction_action, expected_result, lang)

        normalized_prompts.append(
            {
                "action_type": action_type,
                "scene_description": scene_description,
                "interaction_action": interaction_action,
                "expected_result": expected_result,
                "final_prompt": final_prompt,
            }
        )
        used_actions.add(action_type)

        if len(normalized_prompts) >= max_prompts:
            break

    return normalized_prompts


def copy_image_keep_rel(source_path: Path, rel_path: str, image_root: Path) -> Path:
    destination = image_root / rel_path
    ensure_dir(destination.parent)
    if not destination.exists():
        shutil.copy2(source_path, destination)
    return destination


def save_json(path: Path, data: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build i2v prompt JSON from CSV using Qwen3-VL-30B-A3B-Instruct (quality->action->prompt)."
    )
    parser.add_argument("--config", default="synthetic_pipeline/config.yaml", help="Path to config.yaml")
    parser.add_argument("--language", choices=["zh", "en"], default=None, help="Prompt language override")
    parser.add_argument("--max-items", type=int, default=-1, help="Max images to process; -1 means use config")
    parser.add_argument("--batch-size", type=int, default=-1, help="Batch size override")
    parser.add_argument(
        "--max-prompts-per-image",
        type=int,
        default=-1,
        help="Max prompts generated for each suitable image",
    )
    parser.add_argument("--output-json-name", default=None, help="Output JSON file name override")
    parser.add_argument("--input-csv", default=None, help="Input CSV override")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
    except ImportError as e:
        raise ImportError(
            "Missing runtime dependency. Please install torch, pillow, transformers and vllm in the active environment."
        ) from e

    cfg = load_yaml(Path(args.config))
    paths_cfg = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})
    runtime_cfg = cfg.get("runtime", {})
    judge_cfg = cfg.get("judge", {})

    input_csv = Path(args.input_csv or paths_cfg.get("input_csv", ""))
    dataset_root = Path(paths_cfg.get("dataset_root", ""))
    output_json_dir = Path(paths_cfg.get("output_json_dir", "synthetic_pipeline/json"))
    output_image_dir = Path(paths_cfg.get("output_image_dir", "synthetic_pipeline/images"))

    model_path = safe_text(model_cfg.get("path"))
    language = args.language or safe_text(judge_cfg.get("prompt_language", "zh"))
    if language not in {"zh", "en"}:
        language = "zh"

    output_json_name = args.output_json_name or paths_cfg.get("output_json_name", "i2v_prompt_dataset_zh.json")
    if args.output_json_name is None and args.language is not None:
        if language == "en":
            output_json_name = re.sub(r"_zh(?=\\.json$)|(?=\\.json$)", "_en", output_json_name, count=1)
        else:
            output_json_name = re.sub(r"_en(?=\\.json$)|(?=\\.json$)", "_zh", output_json_name, count=1)
    if not output_json_name.endswith(".json"):
        output_json_name = f"{output_json_name}.json"
    output_json_path = output_json_dir / output_json_name

    batch_size = args.batch_size if args.batch_size > 0 else int(runtime_cfg.get("batch_size", 8))
    max_items_cfg = int(runtime_cfg.get("max_items", 0))
    max_items = max_items_cfg if args.max_items < 0 else args.max_items
    max_prompts = (
        args.max_prompts_per_image if args.max_prompts_per_image > 0 else int(judge_cfg.get("max_prompts_per_image", 4))
    )
    max_prompts = max(1, max_prompts)
    save_every = max(1, int(runtime_cfg.get("save_every", 40)))

    if not input_csv.exists():
        raise FileNotFoundError(f"input_csv not found: {input_csv}")
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset_root not found: {dataset_root}")
    if not model_path:
        raise ValueError("model.path is empty in config")

    ensure_dir(output_json_dir)
    ensure_dir(output_image_dir)

    available_gpus = torch.cuda.device_count()
    tp_cfg = runtime_cfg.get("tensor_parallel_size", None)
    if tp_cfg is None:
        tp_size = available_gpus if available_gpus > 0 else 1
    else:
        tp_size = int(tp_cfg)
        if available_gpus > 0:
            tp_size = max(1, min(tp_size, available_gpus))
        else:
            tp_size = 1

    rejected_json_path = output_json_dir / output_json_name.replace(".json", "_rejected.json")

    print(f"[Init] input_csv={input_csv}")
    print(f"[Init] dataset_root={dataset_root}")
    print(f"[Init] model={model_path}")
    print(f"[Init] language={language}, batch_size={batch_size}, max_items={max_items}, max_prompts_per_image={max_prompts}")
    print(f"[Init] output_json={output_json_path}")
    print(f"[Init] rejected_json={rejected_json_path}")
    print(f"[Init] output_images={output_image_dir}")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=float(runtime_cfg.get("gpu_memory_utilization", 0.9)),
        max_model_len=int(runtime_cfg.get("max_model_len", 8192)),
        limit_mm_per_prompt={"image": 1},
        max_num_seqs=int(runtime_cfg.get("max_num_seqs", batch_size)),
        enable_prefix_caching=bool(runtime_cfg.get("enable_prefix_caching", True)),
        disable_log_stats=bool(runtime_cfg.get("disable_log_stats", True)),
    )

    sampling = SamplingParams(
        temperature=float(judge_cfg.get("temperature", 0.1)),
        max_tokens=int(judge_cfg.get("max_tokens", 1024)),
    )

    rows: List[Dict[str, str]] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if max_items > 0:
        rows = rows[:max_items]

    output_records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []
    processed = 0
    kept_images = 0

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]

        quality_inputs = []
        quality_metas = []

        for row_index, row in enumerate(chunk, start=start + 1):
            rel_path = normalize_rel_path(row.get("saved_image_path", ""))
            if not rel_path:
                print(f"[Skip] row {row_index}: saved_image_path is empty")
                continue

            source_path = dataset_root / rel_path
            if not source_path.exists():
                print(f"[Skip] row {row_index}: file not found: {source_path}")
                continue

            caption = safe_text(row.get("llava_cap")) or safe_text(row.get("name"))

            try:
                image = Image.open(source_path).convert("RGB")
            except Exception as e:
                print(f"[Skip] row {row_index}: failed to open image {source_path}: {e}")
                continue

            instruction = build_quality_instruction(language, max_prompts, caption)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": instruction},
                    ],
                }
            ]
            prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            quality_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": image}})
            quality_metas.append(
                {
                    "row_index": row_index,
                    "video_id": safe_text(row.get("video_id")),
                    "noun_cls": safe_text(row.get("noun_cls")),
                    "verb_cls": safe_text(row.get("verb_cls")),
                    "saved_image_path": rel_path,
                    "source_image_path": str(source_path),
                    "caption": caption,
                    "image": image,
                }
            )

        if not quality_inputs:
            continue

        quality_outputs = llm.generate(quality_inputs, sampling_params=sampling, use_tqdm=False)
        processed += len(quality_metas)

        prompt_inputs = []
        prompt_metas = []

        for meta, out in zip(quality_metas, quality_outputs):
            raw_text = out.outputs[0].text if out.outputs else ""
            quality_result = parse_quality_result(raw_text, max_prompts)
            if not quality_result["quality_pass"]:
                rejected_records.append({
                    "row_index": meta["row_index"],
                    "video_id": meta.get("video_id", ""),
                    "noun_cls": meta.get("noun_cls", ""),
                    "verb_cls": meta.get("verb_cls", ""),
                    "saved_image_path": meta.get("saved_image_path", ""),
                    "caption": meta.get("caption", ""),
                    "reject_reason": "quality_pass=false",
                    "quality_score": quality_result.get("quality_score"),
                    "quality_reasons": quality_result.get("quality_reasons", []),
                    "model_raw_output": raw_text,
                })
                continue
            if not quality_result["suitable"]:
                rejected_records.append({
                    "row_index": meta["row_index"],
                    "video_id": meta.get("video_id", ""),
                    "noun_cls": meta.get("noun_cls", ""),
                    "verb_cls": meta.get("verb_cls", ""),
                    "saved_image_path": meta.get("saved_image_path", ""),
                    "caption": meta.get("caption", ""),
                    "reject_reason": "suitable=false",
                    "quality_score": quality_result.get("quality_score"),
                    "quality_reasons": quality_result.get("quality_reasons", []),
                    "suitability_reasons": quality_result.get("suitability_reasons", []),
                    "model_raw_output": raw_text,
                })
                continue

            recommended_actions = quality_result["recommended_actions"]
            prompt_instruction = build_prompt_instruction(
                language,
                max_prompts,
                meta["caption"],
                recommended_actions=recommended_actions,
            )
            prompt_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": meta["image"]},
                        {"type": "text", "text": prompt_instruction},
                    ],
                }
            ]
            prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            prompt_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": meta["image"]}})
            prompt_metas.append(
                {
                    **meta,
                    "quality_score": quality_result["quality_score"],
                    "quality_reasons": quality_result["quality_reasons"],
                    "current_vertical_tilt": quality_result["current_vertical_tilt"],
                    "suitability_reasons": quality_result["suitability_reasons"],
                    "recommended_actions": recommended_actions,
                }
            )

        if not prompt_inputs:
            if processed % save_every == 0:
                save_json(output_json_path, output_records)
                save_json(rejected_json_path, rejected_records)
                print(f"[Progress] processed={processed} kept={kept_images} rejected={len(rejected_records)} prompts={len(output_records)}")
            continue

        prompt_outputs = llm.generate(prompt_inputs, sampling_params=sampling, use_tqdm=False)

        for meta, out in zip(prompt_metas, prompt_outputs):
            raw_text = out.outputs[0].text if out.outputs else ""
            parsed_prompts = parse_prompt_result(
                raw_text=raw_text,
                caption=meta["caption"],
                lang=language,
                max_prompts=max_prompts,
                preferred_actions=meta["recommended_actions"],
            )
            if not parsed_prompts:
                continue

            copied_path = copy_image_keep_rel(Path(meta["source_image_path"]), meta["saved_image_path"], output_image_dir)
            kept_images += 1

            for idx, prompt_item in enumerate(parsed_prompts, start=1):
                prompt_id = f"{meta['video_id']}_{prompt_item['action_type']}_{idx}"
                output_records.append(
                    {
                        "prompt_id": prompt_id,
                        "video_id": meta["video_id"],
                        "row_index": meta["row_index"],
                        "noun_cls": meta["noun_cls"],
                        "verb_cls": meta["verb_cls"],
                        "saved_image_path": meta["saved_image_path"],
                        "source_image_path": meta["source_image_path"],
                        "copied_image_path": str(copied_path),
                        "caption": meta["caption"],
                        "quality_score": meta["quality_score"],
                        "quality_reasons": meta["quality_reasons"],
                        "current_vertical_tilt": meta.get("current_vertical_tilt", ""),
                        "suitability_reasons": meta["suitability_reasons"],
                        "action_type": prompt_item["action_type"],
                        "scene_description": prompt_item["scene_description"],
                        "interaction_action": prompt_item["interaction_action"],
                        "expected_result": prompt_item["expected_result"],
                        "prompt": prompt_item["final_prompt"],
                        "language": language,
                    }
                )

        if processed % save_every == 0:
            save_json(output_json_path, output_records)
            save_json(rejected_json_path, rejected_records)
            print(f"[Progress] processed={processed} kept={kept_images} rejected={len(rejected_records)} prompts={len(output_records)}")

    save_json(output_json_path, output_records)
    save_json(rejected_json_path, rejected_records)
    print("[Done] Build finished.")
    print(f"[Done] processed={processed}")
    print(f"[Done] kept_images={kept_images}")
    print(f"[Done] rejected={len(rejected_records)}")
    print(f"[Done] prompts={len(output_records)}")
    print(f"[Done] json={output_json_path}")
    print(f"[Done] rejected_json={rejected_json_path}")


if __name__ == "__main__":
    main()
