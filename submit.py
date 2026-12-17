"""One-shot Modal API trigger. No project imports, local receipts, .env or polling."""

import argparse
import json
import modal

APP = "turaco-nano-v2"
REPO = "turaco-research/turaco-fako-tts-wes"


def submit(approval, prepared, volume_name=APP):
    if approval != "fako-L4-direct":
        raise ValueError("Fako requires approval for both L4 direct trials")
    fn = modal.Function.from_name(APP, "workflow")
    stats = fn.get_current_stats()
    if stats.num_running_inputs or stats.backlog:
        raise RuntimeError("Modal already has an active or queued Fako controller")
    volume = modal.Volume.from_name(volume_name)

    def read(path):
        return json.loads(b"".join(volume.read_file(path)))

    smoke = read("small/passed.json")
    if (
        smoke["upstream"] != "a4a6054db281f0f34f3d44d626a972a44560dc83"
        or smoke["metrics"]["prompts"] != 4
    ):
        raise RuntimeError("missing smoke receipt")
    if (
        prepared
        and read("full/ready.json")["ctc"] != "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
    ):
        raise RuntimeError("missing preparation receipt")
    if prepared and any(
        f.path.lstrip("/") == "full/selection.json" for f in volume.listdir("full")
    ):
        raise RuntimeError("selection locked; do not restart training")
    return fn.spawn(REPO, approval, "L4", prepared).object_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approve", required=True)
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--volume", default=APP)
    args = parser.parse_args()
    print(submit(args.approve, args.prepared, args.volume))
