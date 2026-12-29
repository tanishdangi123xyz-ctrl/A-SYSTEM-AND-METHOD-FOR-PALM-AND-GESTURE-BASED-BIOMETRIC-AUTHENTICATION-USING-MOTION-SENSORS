import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Union

from PIL import Image
import torch

CORE_DIR = Path(__file__).resolve().parent
NEW_DIR = CORE_DIR.parent

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from Model import Model
from PalmVeinDataset import get_transforms


def run_inference(
    subject_name: str,
    image_files: Optional[List[Union[str, Path]]] = None,
    weights_path: Optional[Union[str, Path]] = None,
    output_json_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[float]]:
    """
    1. Loads the model with weights stored in model_weights_55.pth.
    2. Takes subject directory name as input.
    3. Selects two images (or image_files if provided) and passes them through the model.
    4. Stores the embeddings in embeddings_demo.json under "subject" > "embedding".
    5. Returns dictionary mapping image filename -> 32-float embedding list.
    """
    if weights_path is None:
        weights_path = NEW_DIR / "training_metadata" / "model_weights_55.pth"
    else:
        weights_path = Path(weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found at: {weights_path}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Model()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Process subject directory
    processed_dir = NEW_DIR / "data" / "processed"
    subj_dir = processed_dir / subject_name
    if not subj_dir.exists():
        raise FileNotFoundError(f"Subject directory not found at: {subj_dir}")

    if image_files is None or len(image_files) == 0:
        all_imgs = sorted(list(subj_dir.glob("*.png")))
        if len(all_imgs) < 2:
            raise ValueError(f"Subject directory {subj_dir} contains fewer than 2 images.")
        selected_imgs = random.sample(all_imgs, 2)
    else:
        selected_imgs = [Path(f) if isinstance(f, str) else f for f in image_files[:2]]

    transform = get_transforms(is_train=False)

    embeddings_result = {}
    with torch.no_grad():
        for img_path in selected_imgs:
            if not img_path.exists():
                img_path = subj_dir / img_path.name

            with Image.open(img_path) as img:
                img = img.convert("L")
                tensor = transform(img).unsqueeze(0).to(device)

            emb = model(tensor)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            emb_list = emb.squeeze(0).cpu().numpy().tolist()

            embeddings_result[img_path.name] = emb_list

    # Save / Update embeddings_demo.json
    if output_json_path is None:
        output_json_path = NEW_DIR / "embeddings" / "embeddings_demo.json"
    else:
        output_json_path = Path(output_json_path)

    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    demo_data = {}
    if output_json_path.exists():
        try:
            with open(output_json_path, "r") as f:
                demo_data = json.load(f)
        except Exception:
            demo_data = {}

    demo_data[subject_name] = embeddings_result

    with open(output_json_path, "w") as f:
        json.dump(demo_data, f, indent=2)

    print(f"[INFERENCE] Extracted embeddings for {subject_name} ({list(embeddings_result.keys())})")
    print(f"[INFERENCE] Saved to {output_json_path}")

    return embeddings_result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        subj = sys.argv[1]
    else:
        subj = "subject002"
    run_inference(subj)
