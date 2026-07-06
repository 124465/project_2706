from pathlib import Path
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "RUGD"
IMAGES_ROOT = DATA_ROOT / "images"
TRAIN_SPLIT = DATA_ROOT / "train.txt"
VAL_SPLIT = DATA_ROOT / "val.txt"
TRAIN_SCENES = DATA_ROOT / "train_scenes.txt"
VAL_SCENES = DATA_ROOT / "val_scenes.txt"

SEED = 42
VAL_RATIO = 0.2


def list_scenes():
    return sorted(path.name for path in IMAGES_ROOT.iterdir() if path.is_dir())


def list_scene_samples(scene_name):
    scene_root = IMAGES_ROOT / scene_name
    return sorted(
        path.relative_to(IMAGES_ROOT).as_posix()
        for path in scene_root.glob("*.png")
    )


def write_lines(file_path: Path, items):
    file_path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def split_scenes(scenes):
    rng = random.Random(SEED)
    scene_names = scenes[:]
    rng.shuffle(scene_names)

    if len(scene_names) <= 1:
        return scene_names, []

    val_count = max(1, int(round(len(scene_names) * VAL_RATIO)))
    val_count = min(val_count, len(scene_names) - 1)
    val_scenes = sorted(scene_names[:val_count])
    train_scenes = sorted(scene_names[val_count:])
    return train_scenes, val_scenes


def main():
    if not IMAGES_ROOT.exists():
        raise FileNotFoundError(f"Missing prepared dataset directory: {IMAGES_ROOT}")

    scenes = list_scenes()
    train_scenes, val_scenes = split_scenes(scenes)

    train_samples = []
    val_samples = []

    for scene_name in train_scenes:
        train_samples.extend(list_scene_samples(scene_name))

    for scene_name in val_scenes:
        val_samples.extend(list_scene_samples(scene_name))

    write_lines(TRAIN_SCENES, train_scenes)
    write_lines(VAL_SCENES, val_scenes)
    write_lines(TRAIN_SPLIT, train_samples)
    write_lines(VAL_SPLIT, val_samples)

    print(
        "Finished split: "
        f"{len(train_scenes)} train scenes / {len(val_scenes)} val scenes, "
        f"{len(train_samples)} train images / {len(val_samples)} val images"
    )


if __name__ == "__main__":
    main()
