"""
src/verify.py

Use the trained model: enroll a palm, then check a new image against it.

This is the "deployment" side of the project -- it does NOT train anything.
It loads the checkpoint produced by train_final.py and does two things:

  enroll  - compute an embedding for one or more images of a palm and save
            it under a subject id, so it can be checked against later.
  check   - compute an embedding for a new image and compare it (cosine
            similarity) against an enrolled subject's embedding, accepting
            or rejecting based on a similarity threshold.

Examples (run from inside src/):

    python verify.py enroll --subject-id alice_left \\
        --images ../data/processed/subject001/sample_000.png \\
                 ../data/processed/subject001/sample_001.png

    python verify.py check --subject-id alice_left \\
        --image ../data/processed/subject001/sample_004.png

    python verify.py check --subject-id alice_left \\
        --image ../data/processed/subject017/sample_000.png --threshold 0.6

What threshold to use is not a fixed constant -- it's a choice about how
strict you want to be, and it trades FAR against FRR. See DOCUMENTATION.md
section 7 for what the options (EER threshold, 1% FAR threshold, 0-observed-
FAR threshold) mean and roughly what they cost in each direction on this
dataset/model. The --threshold default below (0.5) is a reasonable starting
point for exploring, not a validated operating point -- re-derive one from
evaluate_5fold.py's output for anything that matters.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from dataset_224 import eval_transform
from ResNet18_32 import ResNet18_32

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "model.pt")
ENROLLMENTS_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "enrollments.json")

DEFAULT_THRESHOLD = 0.5  # see module docstring -- pick a real one from DOCUMENTATION.md section 7


def load_model():
    if not os.path.exists(CHECKPOINT_PATH):
        sys.exit(
            f"No checkpoint found at {CHECKPOINT_PATH}.\n"
            f"Train one first:  cd src && python train_final.py"
        )
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model = ResNet18_32()
    model.model.fc = nn.Sequential(
        nn.Dropout(p=ckpt.get("dropout_p", 0.5)),
        nn.Linear(512, ckpt.get("embed_dim", 32)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def embed_image(model, image_path):
    """Load one image file and return its L2-normalized embedding (1, D)."""
    img = Image.open(image_path)
    tensor = eval_transform(img).unsqueeze(0)  # same deterministic transform used at test time
    with torch.no_grad():
        emb = F.normalize(model(tensor), p=2, dim=1)
    return emb


def load_enrollments():
    if not os.path.exists(ENROLLMENTS_PATH):
        return {}
    with open(ENROLLMENTS_PATH) as f:
        return json.load(f)


def save_enrollments(enrollments):
    os.makedirs(os.path.dirname(ENROLLMENTS_PATH), exist_ok=True)
    with open(ENROLLMENTS_PATH, "w") as f:
        json.dump(enrollments, f, indent=2)


def cmd_enroll(args):
    model = load_model()
    embeddings = [embed_image(model, p) for p in args.images]
    # Average the (already unit-norm) embeddings, then re-normalize -- a
    # simple way to combine several enrollment images of the same palm into
    # one reference vector. Re-run with more --images later to overwrite.
    mean_emb = F.normalize(torch.cat(embeddings, dim=0).mean(dim=0, keepdim=True), p=2, dim=1)

    enrollments = load_enrollments()
    enrollments[args.subject_id] = {
        "embedding": mean_emb.squeeze(0).tolist(),
        "num_images": len(args.images),
        "source_images": args.images,
    }
    save_enrollments(enrollments)
    print(f"Enrolled '{args.subject_id}' from {len(args.images)} image(s).")
    print(f"Saved to {ENROLLMENTS_PATH}")


def cmd_check(args):
    enrollments = load_enrollments()
    if args.subject_id not in enrollments:
        sys.exit(
            f"'{args.subject_id}' is not enrolled yet. Enroll it first:\n"
            f"  python verify.py enroll --subject-id {args.subject_id} --images <files...>"
        )

    model = load_model()
    query_emb = embed_image(model, args.image).squeeze(0)
    enrolled_emb = torch.tensor(enrollments[args.subject_id]["embedding"])

    similarity = torch.dot(query_emb, enrolled_emb).item()  # both unit-norm -> cosine similarity
    accepted = similarity >= args.threshold

    print(f"subject:       {args.subject_id}")
    print(f"image:         {args.image}")
    print(f"similarity:    {similarity:.4f}")
    print(f"threshold:     {args.threshold:.4f}")
    print(f"result:        {'ACCEPT (same palm)' if accepted else 'REJECT (different palm / no match)'}")


def cmd_list(_args):
    enrollments = load_enrollments()
    if not enrollments:
        print("No subjects enrolled yet.")
        return
    print(f"{len(enrollments)} subject(s) enrolled:")
    for subject_id, info in enrollments.items():
        print(f"  {subject_id}  ({info['num_images']} image(s))")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="register a palm under a subject id")
    p_enroll.add_argument("--subject-id", required=True)
    p_enroll.add_argument("--images", nargs="+", required=True, help="one or more image paths of this palm")
    p_enroll.set_defaults(func=cmd_enroll)

    p_check = sub.add_parser("check", help="compare a new image against an enrolled subject")
    p_check.add_argument("--subject-id", required=True)
    p_check.add_argument("--image", required=True)
    p_check.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_check.set_defaults(func=cmd_check)

    p_list = sub.add_parser("list", help="show enrolled subjects")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
