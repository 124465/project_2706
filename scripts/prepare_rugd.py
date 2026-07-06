from pathlib import Path
import shutil

FRAME_ROOT = Path(
    r"D:/PythonProject/project_2607/RUGD/RUGD_frames-with-annotations"
)

MASK_ROOT = Path(
    r"D:/PythonProject/project_2607/RUGD/RUGD_annotations"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "RUGD"
DST_IMG = DATA_ROOT / "images"
DST_MASK = DATA_ROOT / "masks"
METADATA_ROOT = DATA_ROOT / "metadata"
SAMPLES_INDEX = METADATA_ROOT / "samples.txt"
SCENES_INDEX = METADATA_ROOT / "scenes.txt"


def ensure_dirs():
    for path in (DST_IMG, DST_MASK, METADATA_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def validate_roots():
    for path in (FRAME_ROOT, MASK_ROOT):
        if not path.exists():
            raise FileNotFoundError(f"Missing raw RUGD path: {path}")


def list_scene_dirs(root: Path):
    return sorted(path for path in root.iterdir() if path.is_dir())


def copy_scene(scene_dir: Path):
    scene_name = scene_dir.name
    mask_scene = MASK_ROOT / scene_name
    dst_img_scene = DST_IMG / scene_name
    dst_mask_scene = DST_MASK / scene_name
    copied = []

    if not mask_scene.exists():
        print(f"Missing mask scene: {scene_name}")
        return copied

    dst_img_scene.mkdir(parents=True, exist_ok=True)
    dst_mask_scene.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(scene_dir.glob("*.png")):
        rel_path = Path(scene_name) / img_path.name
        mask_path = mask_scene / img_path.name

        if not mask_path.exists():
            print(f"Missing mask file: {rel_path.as_posix()}")
            continue

        shutil.copy2(img_path, dst_img_scene / img_path.name)
        shutil.copy2(mask_path, dst_mask_scene / img_path.name)
        copied.append(rel_path.as_posix())

    return copied


def write_index(file_path: Path, items):
    file_path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def main():
    validate_roots()
    ensure_dirs()

    scenes = [scene_dir.name for scene_dir in list_scene_dirs(FRAME_ROOT)]
    all_samples = []

    for scene_dir in list_scene_dirs(FRAME_ROOT):
        all_samples.extend(copy_scene(scene_dir))

    write_index(SCENES_INDEX, scenes)
    write_index(SAMPLES_INDEX, all_samples)

    print(f"Finished: {len(all_samples)} images across {len(scenes)} scenes")


if __name__ == "__main__":
    main()
