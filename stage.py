"""Upload only corpus inputs or completed ratings."""

import os
import sys
from pathlib import Path

import modal
from dotenv import load_dotenv

load_dotenv()


def stage(action):
    if action == "secret":
        if not os.getenv("HF_TOKEN"):
            raise ValueError("HF_TOKEN required")
        modal.Secret.objects.create(
            os.getenv("MODAL_SECRET", "turaco-hf"), {"HF_TOKEN": os.environ["HF_TOKEN"]}
        )
        return
    volume = modal.Volume.from_name(
        os.getenv("VOLUME", "turaco-nano-v2"), create_if_missing=True
    )
    if action == "corpus":
        src = Path(os.environ["CV_DIR"]).resolve()
        files = list(src.glob("*.tsv")) + list(src.glob("clips/*.mp3"))
        if len(list(src.glob("clips/*.mp3"))) != 9417:
            raise ValueError("expected CV27 wes")
        dest = "wes"
    elif action == "ratings":
        src = Path("work/ratings")
        files = list(src.glob("*.csv"))
        if len(files) < 3:
            raise ValueError("missing ratings")
        dest = "ratings"
    else:
        raise ValueError(action)
    with volume.batch_upload() as batch:
        for path in files:
            if not path.resolve().is_relative_to(src.resolve()):
                raise ValueError(path)
            batch.put_file(path, f"/{dest}/{path.relative_to(src)}")


if __name__ == "__main__":
    stage(sys.argv[1])
