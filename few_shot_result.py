import os
import json
import re
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
import openai  # for RateLimitError
from PIL import Image

load_dotenv()
client = AsyncOpenAI()
MODEL_NAME = "gpt-5.1-2025-11-13"

# -------------------------
# PATHS – ADJUST TO YOUR SETUP
# -------------------------

ROOT = "/home/jovyan/visual_agent"

MATCH_RESULTS_DIR   = os.path.join(ROOT, "match_results")          # matched_* JSONs
PRED_DESC_DIR       = os.path.join(ROOT, "input_desc_pred")        # descriptors for BLUE boxes
RADAR_DESC_DIR      = os.path.join(ROOT, "example_desc_radar")     # descriptors for radar examples (GREEN)
FP_DESC_DIR         = os.path.join(ROOT, "example_desc_fp")        # descriptors for FP examples (RED)

# raw images (you MUST adjust these to where the actual PNG/JPG live)
PRED_IMG_DIR        = os.path.join(ROOT, "input_images")           # prediction images (with blue boxes)
RADAR_IMG_DIR       = os.path.join("/home/jovyan/visual_agent/DOTA_radar_only/viz")  # radar example images
FP_IMG_DIR          = os.path.join("/home/jovyan/visual_agent/fp_examples")     # non-radar example images

OUT_DIR             = os.path.join(ROOT, "few_shot_results")
VIZ_DIR             = os.path.join(ROOT, "few_shot_viz")           # where to save 7-image montages
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# -------------------------
# PROMPT – RADAR-RECALL PRIORITY
# -------------------------

CLASSIFY_PROMPT = """
You are a reasoning model for overhead/satellite imagery **descriptions**.

Input you will get (as JSON inside the user message):
- ONE prediction detection (candidate object from model output), with:
  - global_context: description of the whole scene
  - detection: description of the candidate object (shape, support surface, surroundings, etc.)
- THREE **radar reference** detections: each is a known radar or radar-related hardware.
- THREE **non_radar reference** detections: each is a known non-radar object (buildings, generic vehicles,
  vegetation, shadows, clutter, etc.).

All information is textual descriptions of what is visible in the imagery.

Your task:
- Decide whether the **prediction detection** is a "radar" or a "false_positive" (not radar),
  by comparing its properties to BOTH the radar references and the non-radar references.

PRIORITY (very important):
- The main goal is to **catch radars**. It is acceptable to produce more false alarms.
- If the evidence is mixed, ambiguous, or incomplete, you should lean toward **"radar"**.
- Only choose **"false_positive"** when there is **clear, strong evidence** that the object matches non-radar patterns
  and a radar interpretation is implausible.

How to reason:

1) Understand the prediction object itself:
   - shape (elongated, cross-shaped, tower-like, compact, irregular),
   - structure (arms/booms/panels/arrays vs smooth roof / organic foliage / flat shadow),
   - support surface (technical pad, vehicle chassis, bare soil position, building roof, road, vegetation),
   - local surroundings (pads, cable trenches, other technical vehicles, launchers, domes, shelters, vs ordinary houses,
     parking lots, random fields, forest, water, etc.).

2) Compare to **radar references**:
   - Does it resemble any radar examples in shape or complexity (cross-arms, masts, tall mounted structure,
     elongated technical vehicle on pad, dome with associated equipment, etc.)?
   - Is its placement and local context similar to radar examples (inside a prepared technical site, on a dedicated pad,
     among other military vehicles / launchers / support cabins)?
   - If it shows partial similarity to radar references and the context is at least plausible for a technical site,
     this is enough to lean toward **"radar"**.

3) Compare to **non_radar references**:
   - Does it look strongly like the non-radar patterns (simple building roof, generic truck, tree/vegetation clump,
     shadow region, ground disturbance, generic warehouse/industrial building, normal civilian environment)?
   - Only when similarity to non-radar patterns is strong and radar-like interpretations are weak should you choose
     **"false_positive"**.

Decision rule:
- If the object is plausibly radar-like (even with some uncertainty) and does not clearly match non-radar patterns,
  choose **"radar"**.
- Choose **"false_positive"** only when both shape and context fit typical non-radar examples and clearly conflict
  with radar examples.

Use BOTH:
- LOCAL properties: shape, geometric details, texture, support surface, local context region.
- GLOBAL context: type of site, layout, presence or absence of other technical/military structures.

------------------------------
Output format (STRICT)
------------------------------

Return ONLY a JSON object:

{
  "id": <integer>,                   // detection id of the prediction
  "label": "radar" | "false_positive",
  "confidence": <float>,             // 0.0–1.0
  "reason": "<2–4 sentence explanation>"
}

Guidelines for the label:
- Use "radar" when:
  - The object has any reasonably radar-like or launcher-like shape or structure (arrays/booms/panels, long technical
    vehicles, mast/tower with panels, dome with associated hardware, etc.), OR
  - It sits on a technical pad or within a military/air-defense/technical site layout similar to radar references,
    AND there is no strong evidence it is a mundane non-radar object.

- Use "false_positive" when:
  - The object clearly matches typical non-radar patterns (simple rectangular roof, generic truck or bus,
    tree or vegetation mass, pond or water patch, shadow region, random ground texture), AND
  - The wider context is clearly ordinary (civilian buildings, warehouses, random fields/forest) with little sign of
    specialized technical infrastructure, AND
  - It does NOT plausibly resemble the radar references.

Confidence:
- > 0.85 when the prediction very strongly matches one side and clearly conflicts with the other.
- 0.65–0.85 when evidence is moderate but clearly favours one side.
- 0.50–0.64 when evidence is mixed or weak; in that case, still choose the better-supported side but explain uncertainty.
  With this project’s priority, ambiguous cases should usually be marked as **"radar"** with mid-range confidence.

Reason:
- 2–4 sentences.
- Explain WHY visually/contextually you chose radar or false_positive:
  - mention shape/structure, support surface, surrounding site type, similarity to radar vs non-radar patterns,
    and why ambiguity is resolved in that direction.
- Do NOT mention file paths, internal ids, or the words "radar_reference"/"nonradar_reference" in the reason.
- Do NOT describe the JSON itself; just describe the object and context.
"""
def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def extract_json(text: str) -> str:
    """
    Try to recover a JSON object from a messy string.
    1) If there are ```json fences, extract inside them.
    2) Otherwise, find the first '{' and walk until braces balance.
    """
    fence = re.search(r"```json\s*(\{.*?\})\s*```", text,
                      flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1)

    start = text.find("{")
    if start == -1:
        raise ValueError(f"No opening '{{' found in: {text[:200]}...")

    depth = 0
    end = None
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end is None:
        raise ValueError(f"No complete JSON object found in: {text[:200]}...")

    return text[start:end + 1]


def get_response_text(response) -> str:
    """
    Extract plain text from Responses API payload.
    Handles both response.output_text and manual aggregation.
    """
    t = getattr(response, "output_text", None)
    if t is not None:
        return t.strip()

    chunks = []
    for out in response.output:
        if out.type != "message":
            continue
        for item in out.content:
            if item.type == "output_text":
                txt = getattr(item, "text", "")
                if hasattr(txt, "value"):
                    txt = txt.value
                chunks.append(txt)
    return "".join(chunks).strip()


def find_detection(desc_json, det_id_int: int):
    """Find detection with 'id' == det_id_int in descriptor JSON."""
    for d in desc_json.get("detections", []):
        if d.get("id") == det_id_int:
            return d
    raise KeyError(f"detection id {det_id_int} not found")


def strip_label_fields(det: dict) -> dict:
    """Remove label-related fields so the model can’t shortcut."""
    det = dict(det)  # shallow copy
    for k in ["radar_label", "box_color", "classification_reason", "radar_reason"]:
        det.pop(k, None)
    return det


def format_ref_block(ref_type: str, example_image: str,
                     example_det_id: str, global_ctx: dict, det_desc: dict):
    """
    ref_type: 'radar_reference' or 'nonradar_reference'
    example_image: string
    example_det_id: 'id_1' etc.
    """
    return {
        "type": ref_type,
        "image": example_image,
        "detection_id": example_det_id,
        "global_context": global_ctx,
        "detection": det_desc
    }


def load_image_safe(path: str, size=(256, 256)):
    """Load and resize an image; return None if anything fails."""
    try:
        img = Image.open(path).convert("RGB")
        if size is not None:
            img = img.resize(size)
        return img
    except Exception:
        return None


def build_montage(pred_img_path: str,
                  radar_img_paths: list,
                  fp_img_paths: list,
                  out_path: str,
                  tile_size=(256, 256)):
    """
    Create a 7-image montage:
    Row 1: [prediction, radar1, radar2, radar3]
    Row 2: [blank,      fp1,    fp2,    fp3]
    """
    imgs = []

    paths_in_order = [pred_img_path] + radar_img_paths + fp_img_paths
    for p in paths_in_order:
        img = load_image_safe(p, tile_size)
        if img is None:
            # If we can't load any of them, just skip montage
            return
        imgs.append(img)

    w, h = tile_size
    cols, rows = 4, 2
    canvas = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))

    positions = [
        (0, 0), (1, 0), (2, 0), (3, 0),   # pred, 3 radars
        (1, 1), (2, 1), (3, 1)            # 3 fps
    ]

    for img, (cx, cy) in zip(imgs, positions):
        canvas.paste(img, (cx * w, cy * h))

    canvas.save(out_path)


# -------------------------
# MAIN (ASYNC)
# -------------------------

async def main():
    match_files = [
        os.path.join(MATCH_RESULTS_DIR, f)
        for f in os.listdir(MATCH_RESULTS_DIR)
        if f.endswith(".json")
    ]
    match_files.sort()

    for match_path in match_files:
        base_name = os.path.basename(match_path)
        out_path = os.path.join(OUT_DIR, base_name)  # one output JSON per input image

        # Skip only if file exists AND has non-empty detections
        if os.path.exists(out_path):
            try:
                existing = load_json(out_path)
                if existing.get("detections"):
                    print(f"Skipping {base_name}: classification already exists.")
                    continue
                else:
                    print(f"Re-processing {base_name}: existing file has empty detections.")
            except Exception:
                pass

        match_data = load_json(match_path)

        if "input_image" not in match_data or "detections" not in match_data:
            print(f"Skipping {base_name}: not a per-image match file (no 'input_image'/'detections').")
            continue

        print(f"Processing matches in {base_name} ...")

        input_image_id = match_data["input_image"]  # e.g. "2_9_png.rf...._radar_pred_thr0.30"

        # Descriptor for the prediction image (BLUE boxes)
        pred_desc_path = os.path.join(PRED_DESC_DIR, f"{input_image_id}.json")
        if not os.path.exists(pred_desc_path):
            print(f"  WARNING: prediction descriptor not found for {input_image_id}, skipping this image.")
            continue
        pred_desc = load_json(pred_desc_path)

        # Path to raw prediction image (adjust extension/dir if needed)
        pred_img_path = os.path.join(PRED_IMG_DIR, f"{input_image_id}.png")
        if not os.path.exists(pred_img_path):
            # try jpg as fallback
            alt = os.path.join(PRED_IMG_DIR, f"{input_image_id}.jpg")
            if os.path.exists(alt):
                pred_img_path = alt

        results_for_image = {
            "input_image": input_image_id,
            "detections": {}
        }

        # Iterate over each prediction detection id in this image
        for det_key, det_matches in match_data["detections"].items():
            try:
                det_id_int = int(det_key.split("_")[1])
            except Exception:
                print(f"  Bad detection key {det_key}, skipping.")
                continue

            print(f"  Classifying detection {det_key} ...")

            try:
                pred_det_desc = find_detection(pred_desc, det_id_int)
            except KeyError as e:
                print("   ", e)
                continue

            # -----------------------
            # Collect top-3 radar references
            # -----------------------
            radar_refs = []
            radar_imgs_for_viz = []
            for idx, item in enumerate(det_matches.get("top5_radar", [])):
                if idx >= 3:
                    break
                ex_img = item["example_image"]
                ex_det_key = item["example_det"]
                ex_id_int = int(ex_det_key.split("_")[1])

                ex_json_name = f"{ex_img}.json"
                ex_path = os.path.join(RADAR_DESC_DIR, ex_json_name)
                if not os.path.exists(ex_path):
                    alt_name = ex_img.replace("_viz", "")
                    ex_path2 = os.path.join(RADAR_DESC_DIR, f"{alt_name}.json")
                    if os.path.exists(ex_path2):
                        ex_path = ex_path2
                    else:
                        print(f"    Radar example descriptor missing: {ex_json_name}, skipping this reference.")
                        continue

                ex_desc = load_json(ex_path)
                try:
                    ex_det_desc = find_detection(ex_desc, ex_id_int)
                except KeyError:
                    print(f"    Detection {ex_det_key} not found in radar example {ex_json_name}, skipping.")
                    continue

                radar_refs.append(
                    format_ref_block(
                        "radar_reference",
                        ex_img,
                        ex_det_key,
                        ex_desc.get("global_context", {}),
                        strip_label_fields(ex_det_desc),
                    )
                )

                # image path for visualization
                img_path_r = os.path.join(RADAR_IMG_DIR, f"{ex_img}.png")
                if not os.path.exists(img_path_r):
                    alt_r = os.path.join(RADAR_IMG_DIR, f"{ex_img}.jpg")
                    if os.path.exists(alt_r):
                        img_path_r = alt_r
                radar_imgs_for_viz.append(img_path_r)

            # -----------------------
            # Collect top-3 non-radar (FP) references
            # -----------------------
            fp_refs = []
            fp_imgs_for_viz = []
            for idx, item in enumerate(det_matches.get("top5_fp", [])):
                if idx >= 3:
                    break
                ex_img = item["example_image"]
                ex_det_key = item["example_det"]
                ex_id_int = int(ex_det_key.split("_")[1])

                ex_json_name = f"{ex_img}.json"
                ex_path = os.path.join(FP_DESC_DIR, ex_json_name)
                if not os.path.exists(ex_path):
                    alt_name = ex_img.replace("_viz", "")
                    ex_path2 = os.path.join(FP_DESC_DIR, f"{alt_name}.json")
                    if os.path.exists(ex_path2):
                        ex_path = ex_path2
                    else:
                        print(f"    FP example descriptor missing: {ex_json_name}, skipping this reference.")
                        continue

                ex_desc = load_json(ex_path)
                try:
                    ex_det_desc = find_detection(ex_desc, ex_id_int)
                except KeyError:
                    print(f"    Detection {ex_det_key} not found in FP example {ex_json_name}, skipping.")
                    continue

                fp_refs.append(
                    format_ref_block(
                        "nonradar_reference",
                        ex_img,
                        ex_det_key,
                        ex_desc.get("global_context", {}),
                        strip_label_fields(ex_det_desc),
                    )
                )

                img_path_fp = os.path.join(FP_IMG_DIR, f"{ex_img}.png")
                if not os.path.exists(img_path_fp):
                    alt_fp = os.path.join(FP_IMG_DIR, f"{ex_img}.jpg")
                    if os.path.exists(alt_fp):
                        img_path_fp = alt_fp
                fp_imgs_for_viz.append(img_path_fp)

            if not radar_refs or not fp_refs:
                print("    Not enough reference examples, skipping this detection.")
                continue

            # -----------------------
            # Build classification input payload
            # -----------------------
            classification_input = {
                "prediction": {
                    "image_id": input_image_id,
                    "detection_id": det_key,
                    "global_context": pred_desc.get("global_context", {}),
                    "detection": strip_label_fields(pred_det_desc),
                },
                "radar_references": radar_refs,
                "nonradar_references": fp_refs,
            }

            messages = [
                {
                    "role": "system",
                    "content": [
                        {"type": "input_text", "text": CLASSIFY_PROMPT},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Use the following JSON as input. It contains:\n"
                                "- 'prediction': the candidate object to classify.\n"
                                "- 'radar_references': three known radar examples.\n"
                                "- 'nonradar_references': three known non-radar examples.\n\n"
                                "INPUT JSON:\n"
                                + json.dumps(classification_input, ensure_ascii=False)
                                + "\n\nRespond ONLY with the classification JSON described in the instructions."
                            ),
                        }
                    ],
                },
            ]

            try:
                response = await client.responses.create(
                    model=MODEL_NAME,
                    input=messages,
                    max_output_tokens=300,
                )
            except openai.RateLimitError as e:
                print("Hit quota / rate limit, stopping:", e)
                with open(out_path, "w") as f:
                    json.dump(results_for_image, f, indent=2)
                raise SystemExit(1)
            except Exception as e:
                print(f"    Error calling model for {input_image_id} {det_key}: {e}")
                continue

            out_text = get_response_text(response)

            try:
                cls_obj = json.loads(out_text)
            except json.JSONDecodeError:
                try:
                    cls_obj = json.loads(extract_json(out_text))
                except Exception as e:
                    print(f"    Could not parse JSON for {input_image_id} {det_key}: {e}")
                    continue

            results_for_image["detections"][det_key] = {
                "decision": cls_obj,
                "top3_radar": det_matches.get("top5_radar", [])[:3],
                "top3_fp": det_matches.get("top5_fp", [])[:3],
            }

            # -----------------------
            # Build visualization montage
            # -----------------------
            viz_name = f"{input_image_id}_{det_key}.png"
            viz_path = os.path.join(VIZ_DIR, viz_name)
            try:
                build_montage(
                    pred_img_path,
                    radar_imgs_for_viz,
                    fp_imgs_for_viz,
                    viz_path,
                )
            except Exception as e:
                print(f"    Could not build montage for {input_image_id} {det_key}: {e}")

        # Save per-image classification file
        with open(out_path, "w") as f:
            json.dump(results_for_image, f, indent=2)

        print(f"Saved few-shot classification: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
