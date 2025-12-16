import os
import json
import base64
import re
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
import openai  # optional: for RateLimitError handling

load_dotenv()
client = AsyncOpenAI()

MODEL_NAME = "gpt-5.1-2025-11-13"

# Folder with prediction images (BLUE boxes + IDs)
INPUT_IMG_DIR = "/home/jovyan/visual_agent/input_images"  
OUT_DIR = "input_desc_pred"
os.makedirs(OUT_DIR, exist_ok=True)
MASTER_PATH = os.path.join(OUT_DIR, "all_pred_desc.json")

# --------------------------------------------------
# PROMPT: describe predictions (blue boxes), NO labels
# --------------------------------------------------

DESCRIBE_PREDICTIONS_PROMPT = """
You are a computer vision annotator for overhead/satellite imagery.

These images are MODEL PREDICTIONS:
- Thin BLUE bounding boxes show candidate objects detected by a model.
- Each box has a numeric ID drawn inside or very close to it.

Goal:
- For each image, create a structured description that explains:
  (1) The GLOBAL scene context.
  (2) For each box ID: what the object visually looks like, how it is shaped, what it seems to sit on,
      what is around it, and what kind of supporting infrastructure (if any) exists nearby.
- DO NOT decide whether the object is radar or not.
- DO NOT create any label field like radar_label, box_color, classification_reason, true_positive, false_positive, etc.
- These descriptions will later be matched to labeled examples.

VERY IMPORTANT CONSTRAINTS:
- Do NOT mention compass directions or image-relative locations:
  - Avoid words like: north, south, east, west, upper-left, bottom-right, etc.
  - Use relational phrases like: "along a road", "on a paved area", "in an open field",
    "next to a long building", "at the edge of a wooded area".
- When describing any detection, do NOT refer to any other IDs or boxes in the same image:
  - Do not say "near box 2" or "compared to detection 3".
  - Treat each detection as if it were the only one in the scene.
- Do NOT mention bounding-box colors in the output.

Use BOTH:
- GLOBAL context: environment type, dominant land cover, main structures, overall layout.
- LOCAL context: what is inside each box and immediately around it, including placement relative to
  nearby structures such as roads, pads, buildings, storage areas, inventory rows, etc.
- Supporting infrastructure: whether there are nearby vehicles, cabins, pads, or repeated units that
  look like they might function together with the object as a technical or radar-like system.

OUTPUT FORMAT (STRICT):

Return a single JSON object with this structure:

{
  "image_id": "<string>",
  "global_context": {
    "environment_type": "<short phrase, e.g. 'rural wooded area with a narrow road', 'technical site in open bare soil', 'industrial facility with long buildings'>",
    "land_cover": "<one of: 'buildings_and_concrete', 'bare_soil_or_sand', 'vegetation', 'mixed'>",
    "man_made_structures": "<short description of the most prominent man-made structures in the scene>",
    "overall_layout": "<short description of how major elements are arranged, without using compass directions or image corners>",
    "summary": "<1–3 sentences summarizing the scene in neutral, descriptive terms.>"
  },
  "detections": [
    {
      "id": <integer>,

      "coarse_object_category": "<e.g. 'building_or_roof_part', 'vehicle_or_trailer', 'tower_or_mast_like', 'dome_or_round_structure', 'tree_or_vegetation', 'shadow_region', 'ground_texture_or_disturbance', 'other_or_unclear'>",
      "coarse_object_category_explanation": "<1–2 sentences explaining why this region is assigned to that category, using only its own shape, texture, and structure>",

      "geometric_shape": "<short description such as 'long narrow rectangle', 'compact rectangle', 'cross-shaped with three arms', 'wedge or triangular shape', 'irregular blob', etc.>",
      "shape_detail": "<1–2 sentences describing shape more precisely: aspect ratio, straight vs curved edges, corners, any protruding parts, etc.>",

      "dominant_color_and_tone": "<short description like 'light grey roof tone', 'dark green similar to surrounding trees', 'bright concrete', 'dark shadow-like patch'>",

      "support_surface": "<one of: 'building_roof', 'paved_pad_or_concrete', 'road_or_track', 'bare_soil_or_earth', 'vegetation_surface', 'water_surface', 'unknown'>",
      "support_surface_explanation": "<1–2 sentences explaining how you infer this support surface (e.g. continuous with building roof texture, same tone as road, etc.)>",

      "local_context_region": "<short phrase like 'attached to large building block', 'placed on isolated pad in open area', 'beside a road in open ground', 'embedded within tree canopy'>",
      "local_context_explanation": "<1–2 sentences describing the immediate surroundings: nearby buildings, inventory rows, vehicles, trees, open ground, etc., without referring to other box IDs>",

      "relative_scale": "<'very_small', 'small', 'medium', 'large'>",

      "associated_structures_or_equipment": "<describe any visible cables, vehicles, trailers, pads, small units, or repeated elements that look directly attached to or physically integrated with this object. If none are obvious, say 'none clearly visible' or 'unclear'.>",

      "supporting_infrastructure_context": "<1–3 sentences describing whether the wider surroundings look like supporting technical infrastructure for this object: e.g. nearby command or control cabins, generator trucks, specialized vehicles, repeated technical units on pads, or organized rows of equipment. Also mention if the environment instead looks purely civilian or natural with no obvious technical support infrastructure. If no clear supporting infrastructure is visible, state that explicitly.>",

      "texture_and_details": "<1–2 sentences about fine visual texture: smooth roof panels, metallic look, segmented mechanical arms, organic foliage, flat featureless patch, etc.>"
    }
  ]
}

Rules:
- Include EVERY visible box ID in the detections list.
- Do NOT create any fields related to radar or labels (no 'radar_label', 'box_color', 'classification_reason', 'true_positive', 'false_positive', etc.).
- Do NOT invent extra fields or output any text outside the JSON.
- If something is unclear, say it explicitly in the text fields instead of guessing.
"""

# -----------------------------
# HELPERS
# -----------------------------

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def extract_json(text: str) -> str:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON found in text: {text[:200]}...")
    return m.group(0)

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

# -----------------------------
# LOAD EXISTING MASTER (OPTIONAL RESUME)
# -----------------------------

if os.path.exists(MASTER_PATH):
    with open(MASTER_PATH, "r") as f:
        master_index = json.load(f)
else:
    master_index = {}

# -----------------------------
# COLLECT IMAGES
# -----------------------------

image_files = [
    os.path.join(INPUT_IMG_DIR, f)
    for f in os.listdir(INPUT_IMG_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]
image_files.sort()

# -----------------------------
# ASYNC CONCURRENCY
# -----------------------------

_SEM = asyncio.Semaphore(5)        # adjust to your rate limits
_master_lock = asyncio.Lock()      # protect master_index updates

async def _process_one(img_path: str):
    image_id = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(OUT_DIR, f"{image_id}.json")

    # Skip if already processed
    if os.path.exists(out_path):
        print(f"Skipping {image_id}: descriptor already exists.")
        if image_id not in master_index:
            with open(out_path, "r") as f:
                master_index[image_id] = json.load(f)
        return

    print(f"Processing {image_id}...")

    b64_img = encode_image(img_path)
    ext = os.path.splitext(img_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    data_url = f"data:{mime};base64,{b64_img}"

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "input_text", "text": DESCRIBE_PREDICTIONS_PROMPT},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        f"PREDICTION IMAGE\n"
                        f"image_id: {image_id}\n\n"
                        "Describe the global context and every detected bounding box "
                        "as specified. Respond ONLY with the JSON object."
                    ),
                },
                {"type": "input_image", "image_url": data_url},
            ],
        },
    ]

    try:
        async with _SEM:
            response = await client.responses.create(
                model=MODEL_NAME,
                input=messages,
            )
    except openai.RateLimitError as e:
        print("Hit quota / rate limit, stopping:", e)
        return
    except Exception as e:
        print(f"Error on image {image_id}: {e}")
        return

    output_text = get_response_text(response)

    try:
        obj = json.loads(output_text)
    except json.JSONDecodeError:
        json_str = extract_json(output_text)
        obj = json.loads(json_str)

    obj["image_id"] = image_id

    with open(out_path, "w") as f:
        json.dump(obj, f, indent=2)

    async with _master_lock:
        master_index[image_id] = obj

    print(f"Saved prediction descriptor: {out_path}")

async def main():
    tasks = [asyncio.create_task(_process_one(p)) for p in image_files]
    await asyncio.gather(*tasks)

    with open(MASTER_PATH, "w") as f:
        json.dump(master_index, f, indent=2)

    print(f"Saved master prediction descriptor JSON: {MASTER_PATH}")

if __name__ == "__main__":
    asyncio.run(main())
