import os
import json
import re
import base64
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

OUT_DIR             = os.path.join(ROOT, "few_shot_results_with_image")
MONTAGE_DIR         = os.path.join(ROOT, "few_shot_montages")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MONTAGE_DIR, exist_ok=True)

# -------------------------
# PROMPT – RADAR-RECALL PRIORITY
# -------------------------

# -------------------------
# PROMPT
# -------------------------

CLASSIFY_PROMPT = """
You are a reasoning model for overhead/satellite imagery **descriptions and images**.

For each task you receive:

1) Seven images in a fixed order:
   - Image 1: the **prediction image**, where the model's candidate object is shown with a thin BLUE bounding box
     and an ID number.
   - Images 2–4: **radar reference** images, each with at least one thin GREEN bounding box highlighting an object
     that is known to be radar or radar-related hardware.
   - Images 5–7: **non-radar reference** images, each with at least one thin RED bounding box highlighting an object
     that is known to be non-radar (building parts, generic vehicles, vegetation, shadows, clutter, etc.).

2) A JSON blob with structured textual descriptions:
   - "prediction": global_context + detection description for the BLUE-box object.
   - "radar_references": a list of radar reference detections with their global_context and detection descriptions.
   - "nonradar_references": a list of non-radar reference detections with their global_context and detection descriptions.

The textual descriptions:
- Describe geometric shape, texture, support surface (roof, pad, ground, road, vegetation), local surroundings,
  and any associated structures or equipment.
- All reference detections are correctly labeled as radar (GREEN) or non-radar (RED), but the label text itself
  has been removed so you must infer patterns from the descriptions and images.

--------------------------------------
YOUR TASK (bias toward finding radars)
--------------------------------------

Decide whether the **prediction detection** (BLUE box in Image 1) is:

- "radar"          – a true radar or radar-related hardware, or
- "false_positive" – not a radar.

You must base your decision on BOTH:
- visual evidence from the images (especially the BLUE box in Image 1 and the GREEN/RED boxes in reference images), and
- similarities / differences between the prediction descriptions and the reference descriptions.

When evidence is **ambiguous or weak**, you should **lean toward "radar"** if:
- The prediction looks even moderately similar to the radar references in structure or context,
  and does not clearly match common non-radar patterns.

Only choose "false_positive" when there is **clear, strong evidence** that the object matches non-radar patterns
and does **not** plausibly match radar patterns.

--------------------------------------
HOW TO REASON
--------------------------------------

1) Understand the prediction object (BLUE box, Image 1 + prediction description):
   - Shape: elongated, cross-shaped, tower-like, compact, irregular, etc.
   - Mechanical structure: arms/booms/panels/arrays vs smooth roof, organic foliage, flat shadow, or simple box.
   - Support surface: technical pad, vehicle chassis, bare soil site, building roof, road, vegetation.
   - Local surroundings: technical pads, cable trenches, multiple similar vehicles, support cabins, domes, fenced
     compounds, or instead normal houses, warehouses, roads, car parks, random fields, forest, water, etc.
   - Global context: technical / military / air-defense site vs civilian / generic industrial / natural terrain.

2) Compare with **radar references** (GREEN boxes, Images 2–4 + radar_references descriptions):
   - Look for similar types of mechanical complexity (cross-arms, large panels, rotating dishes, tall masts,
     long technical vehicles with equipment, dome-like covers with adjacent electronics).
   - Look for similar placement: isolated pads, organized batteries of vehicles, revetments, circular or rectangular
     launch pads, structured military complexes, etc.

3) Compare with **non-radar references** (RED boxes, Images 5–7 + nonradar_references descriptions):
   - Buildings: plain rectangular roofs, warehouse roofs, building corners, roof clutter.
   - Generic vehicles: cars, trucks, buses without large arrays or masts.
   - Natural features: trees, forest, vegetation clumps, water, bare ground patches.
   - Shadows or texture: flat, dark regions that follow building or tree shapes, noisy ground texture.

4) Decision rule (RADAR-PRIOR):
   - If the prediction object has *any reasonable* similarity to radar references in shape AND sits in a context that
     could plausibly be technical/military, prefer **"radar"** even if the evidence is not perfect.
   - Choose **"false_positive"** only when:
     - The object clearly behaves like a non-radar example (pure roof, vegetation, shadow, random ground), AND
     - Radar-like interpretations are weak or implausible.

--------------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------------

Return ONLY a single JSON object:

{
  "id": <integer>,                   // detection id of the prediction
  "label": "radar" | "false_positive",
  "confidence": <float>,             // 0.0–1.0
  "reason": "<2–4 sentence explanation>"
}

Guidelines:
- Confidence:
  - >0.85 when the match to radar or non-radar is very strong and clear.
  - 0.65–0.85 when the evidence is moderate but leans clearly one way.
  - 0.50–0.64 when evidence is mixed; still choose the side that is slightly better supported.
- In the "reason":
  - Refer to shape/structure, support surface, local surroundings, and overall site type.
  - Explain WHY the prediction aligns more with radar references or non-radar references.
  - Do NOT mention file paths, internal ids, or the names "radar_references"/"nonradar_references".
  - Do NOT talk about the JSON structure itself; talk about the object and its context.
"""

# -------------------------
# HELPERS
# -------------------------

def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def extract_json(text: str) -> str:
    """
    Try to recover a JSON object from a messy string:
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
    for d in desc_json.get("detections", []):
        if d.get("id") == det_id_int:
            return d
    raise KeyError(f"detection id {det_id_int} not found")

def strip_label_fields(det: dict) -> dict:
    det = dict(det)
    for k in ["radar_label", "box_color", "classification_reason", "radar_reason"]:
        det.pop(k, None)
    return det

def format_ref_block(ref_type: str, example_image: str,
                     example_det_id: str, global_ctx: dict, det_desc: dict):
    return {
        "type": ref_type,
        "image": example_image,
        "detection_id": example_det_id,
        "global_context": global_ctx,
        "detection": det_desc
    }

def resolve_image_path(basename: str, search_dirs):
    """
    Try basename + .png / .jpg / .jpeg in given directories.
    Returns first existing path or None.
    """
    for d in search_dirs:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(d, basename + ext)
            if os.path.exists(p):
                return p
    return None

def encode_image_to_data_url(path: str) -> str:
    with open(path, "rb") as f:
        b = f.read()
    ext = os.path.splitext(path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(b).decode("utf-8")

def make_montage(pred_img_path, radar_img_paths, fp_img_paths, out_path,
                 tile_size=(256, 256)):
    """
    Create a 2x4 montage:
    Row 1: pred, radar1, radar2, radar3
    Row 2: fp1, fp2, fp3, (blank)
    """
    cols, rows = 4, 2
    w, h = tile_size
    canvas = Image.new("RGB", (cols * w, rows * h), (30, 30, 30))

    def paste_resized(img_path, col, row):
        if img_path is None:
            return
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            return
        img = img.resize((w, h), Image.BILINEAR)
        canvas.paste(img, (col * w, row * h))

    paste_resized(pred_img_path, 0, 0)
    for i, p in enumerate(radar_img_paths[:3]):
        paste_resized(p, i + 1, 0)
    for i, p in enumerate(fp_img_paths[:3]):
        paste_resized(p, i, 1)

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
        out_path = os.path.join(OUT_DIR, base_name)

        # Skip if already classified
        if os.path.exists(out_path):
            print(f"Skipping {base_name}: classification already exists.")
            continue

        match_data = load_json(match_path)

        if "input_image" not in match_data or "detections" not in match_data:
            print(f"Skipping {base_name}: not a per-image match file.")
            continue

        print(f"Processing matches in {base_name} ...")

        input_image_id = match_data["input_image"]

        # Descriptor for the prediction image (BLUE boxes)
        pred_desc_path = os.path.join(PRED_DESC_DIR, f"{input_image_id}.json")
        if not os.path.exists(pred_desc_path):
            print(f"  WARNING: prediction descriptor not found for {input_image_id}, skipping this image.")
            continue
        pred_desc = load_json(pred_desc_path)

        # Prediction image path
        pred_img_path = resolve_image_path(input_image_id, [PRED_IMG_DIR])
        if pred_img_path is None:
            print(f"  WARNING: prediction image not found for {input_image_id}, skipping this image.")
            continue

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
            # Collect radar references (top 3)
            # -----------------------
            radar_refs = []
            radar_img_paths = []
            for item in det_matches.get("top5_radar", [])[:3]:
                ex_img = item["example_image"]     # e.g. "..._viz"
                ex_det_key = item["example_det"]   # "id_1"
                ex_id_int = int(ex_det_key.split("_")[1])

                ex_json_name = f"{ex_img}.json"
                ex_path = os.path.join(RADAR_DESC_DIR, ex_json_name)
                if not os.path.exists(ex_path):
                    alt_name = ex_img.replace("_viz", "")
                    ex_path2 = os.path.join(RADAR_DESC_DIR, f"{alt_name}.json")
                    if os.path.exists(ex_path2):
                        ex_path = ex_path2
                    else:
                        print(f"    Radar example descriptor missing: {ex_json_name}, skipping this radar ref.")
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

                # radar image path
                radar_img_path = resolve_image_path(ex_img, [RADAR_IMG_DIR])
                radar_img_paths.append(radar_img_path)

            # -----------------------
            # Collect non-radar (FP) references (top 3)
            # -----------------------
            fp_refs = []
            fp_img_paths = []
            for item in det_matches.get("top5_fp", [])[:3]:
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
                        print(f"    FP example descriptor missing: {ex_json_name}, skipping this FP ref.")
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

                fp_img_path = resolve_image_path(ex_img, [FP_IMG_DIR])
                fp_img_paths.append(fp_img_path)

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

            # -----------------------
            # Build multimodal message (1 prediction + up to 3 radar + up to 3 FP images)
            # -----------------------
            image_blocks = []
            order_descriptions = []
            idx = 1

            # prediction image
            image_blocks.append({
                "type": "input_image",
                "image_url": encode_image_to_data_url(pred_img_path),
            })
            order_descriptions.append(f"{idx}) Prediction image with BLUE bounding box for detection {det_key}.")
            idx += 1

            for i, p in enumerate(radar_img_paths):
                if p is None:
                    continue
                image_blocks.append({
                    "type": "input_image",
                    "image_url": encode_image_to_data_url(p),
                })
                order_descriptions.append(f"{idx}) Radar reference image {i+1} with GREEN bounding box on known radar hardware.")
                idx += 1

            for i, p in enumerate(fp_img_paths):
                if p is None:
                    continue
                image_blocks.append({
                    "type": "input_image",
                    "image_url": encode_image_to_data_url(p),
                })
                order_descriptions.append(f"{idx}) Non-radar reference image {i+1} with RED bounding box on known non-radar object.")
                idx += 1

            images_order_text = (
                "You will now see a sequence of images in this exact order:\n" +
                "\n".join(order_descriptions) +
                "\n\nUse BOTH the visual information in these images and the JSON descriptions that follow."
            )

            user_content = [{"type": "input_text", "text": images_order_text}]
            user_content.extend(image_blocks)
            user_content.append({
                "type": "input_text",
                "text": (
                    "Here is the structured JSON with detailed descriptions for the prediction and all references:\n\n"
                    + json.dumps(classification_input, ensure_ascii=False)
                    + "\n\nRespond ONLY with the classification JSON object described in the instructions."
                ),
            })

            messages = [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": CLASSIFY_PROMPT}],
                },
                {
                    "role": "user",
                    "content": user_content,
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

            # Save classification result and references
            results_for_image["detections"][det_key] = {
                "decision": cls_obj,
                "top_radar": det_matches.get("top5_radar", [])[:3],
                "top_fp": det_matches.get("top5_fp", [])[:3],
            }

            # Save montage for this detection
            montage_name = f"{input_image_id}_{det_key}_montage.png"
            montage_path = os.path.join(MONTAGE_DIR, montage_name)
            make_montage(pred_img_path, radar_img_paths, fp_img_paths, montage_path)
            results_for_image["detections"][det_key]["montage_path"] = montage_path

        # Save per-image classification file
        with open(out_path, "w") as f:
            json.dump(results_for_image, f, indent=2)

        print(f"Saved few-shot classification: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
