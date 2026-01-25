import os
import shutil
import random
from pathlib import Path
import pandas as pd

random.seed(42)
UPSAMPLING_K = 1750

REAL_DATA_PATH = r"data\real"
SYNTHETIC_DATA_PATH = r"data\synthetic"

SAMPLED_DATA_PATH = r"data\sampling\sampled"
UPSAMPLED_DATA_PATH = r"data\sampling\upsampled"

SAMPLED_TRAIN_DATA_PATH = r"data\sampling\mixed_upsampled_train"
SAMPLED_TEST_DATA_PATH = r"data\sampling\test"


def sample():
    source_dir = Path(REAL_DATA_PATH)
    mapping_xlsx_path = Path(REAL_DATA_PATH + r"\Zuordnung.xlsx")
    output_20_dir = Path(SAMPLED_DATA_PATH)
    output_80_dir = Path(SAMPLED_TEST_DATA_PATH)

    # Create output directories if they don't exist
    output_20_dir.mkdir(parents=True, exist_ok=True)
    output_80_dir.mkdir(parents=True, exist_ok=True)
    for f in output_20_dir.glob("*"):
        if f.is_file():
            f.unlink()

    for f in output_80_dir.glob("*"):
        if f.is_file():
            f.unlink()
    # Read the Excel mapping file (expects columns "file" and "label")
    mapping_df = pd.read_excel(mapping_xlsx_path).set_index("file")
    # Collect all JPEG files (case-insensitive)
    jpeg_files = [
        f for f in source_dir.glob("*") if f.suffix.lower() in [".jpg", ".jpeg"]
    ]

    # Shuffle and initial split into 20% / 80%
    random.shuffle(jpeg_files)
    split_index = int(0.37 * len(jpeg_files))
    files_20 = jpeg_files[:split_index]
    files_80 = jpeg_files[split_index:]

    # Ensure each label appears at least once in the 80% split
    # Create mapping of file to label for quick lookup
    def get_label(file_path):
        file_id = int(file_path.stem)
        return mapping_df.loc[file_id]["label"]

    # Build sets of labels in each split
    labels_20 = {}
    labels_80 = set()
    for f in files_20:
        labels_20.setdefault(get_label(f), []).append(f)
    for f in files_80:
        labels_80.add(get_label(f))

    # For any label missing in files_80, move one from files_20 to files_80
    for label, files in labels_20.items():
        if label not in labels_80 and files:
            # Move one random file of this label to files_80
            to_move = files.pop()
            files_20.remove(to_move)
            files_80.append(to_move)
            labels_80.add(label)

    # Function to write new Zuordnung.xlsx in respective split folders
    def write_mapping(split_files, split_dir):
        df = pd.DataFrame(
            [{"file": f.stem, "label": get_label(f)} for f in split_files]
        )
        excel_path = split_dir / "Zuordnung.xlsx"
        df.to_excel(excel_path, index=False)

    # Copy files and write mappings
    for f in files_20:
        shutil.copy(f, output_20_dir / f.name)
    for f in files_80:
        shutil.copy(f, output_80_dir / f.name)
    write_mapping(files_20, output_20_dir)
    write_mapping(files_80, output_80_dir)

    print(f"Copied {len(files_20)} files to {output_20_dir}")
    print(f"Copied {len(files_80)} files to {output_80_dir}")


def upsample_sampled_dir():
    # Paths
    source_dir = Path(SAMPLED_DATA_PATH)
    mapping_xlsx = (
        source_dir / "Zuordnung.xlsx"
    )  # Excel with columns "file" and "label"
    output_dir = Path(UPSAMPLED_DATA_PATH)  # where upsampled images will go
    # Prepare output
    output_dir.mkdir(parents=True, exist_ok=True)
    for f in output_dir.glob("*"):
        if f.is_file():
            f.unlink()

    # Load mapping: expect columns ["file", "label"]
    mapping_df = pd.read_excel(mapping_xlsx).set_index("file")

    # Collect image paths
    images = [p for p in source_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}]

    # Group files by label
    files_by_label = {}
    for img in images:
        file_id = int(img.stem)
        label = mapping_df.loc[file_id, "label"]
        files_by_label.setdefault(label, []).append(img)

    # Upsample per class
    upsampled_files = []
    for label, file_list in files_by_label.items():
        count = len(file_list)
        if count < UPSAMPLING_K:
            # sample with replacement to reach UPSAMPLING_K
            extra = random.choices(file_list, k=(UPSAMPLING_K - count))
            file_list = file_list + extra
        upsampled_files.extend(file_list)

    # Copy and build new mapping
    new_mapping = []
    for src_path in upsampled_files:
        base = src_path.stem
        ext = src_path.suffix

        # determine a unique dest name with 'r_' prefix
        dest_stem = f"r_{base}"
        counter = 1
        while (output_dir / f"{dest_stem}{ext}").exists():
            dest_stem = f"r_{base}_{counter}"
            counter += 1
        dest_name = f"{dest_stem}{ext}"

        # copy file
        shutil.copy(src_path, output_dir / dest_name)

        # record the exact filename (without extension) and its label
        orig_id = int(src_path.stem)
        new_mapping.append(
            {"file": dest_stem, "label": mapping_df.loc[orig_id, "label"]}
        )

    # Write new Zuordnung.xlsx with matching filenames
    new_df = pd.DataFrame(new_mapping)
    new_df.to_excel(output_dir / "Zuordnung.xlsx", index=False)

    print(f"Balanced dataset created at {output_dir} with {len(upsampled_files)} files")


def sample_and_merge():
    ratio_real_data = 1.0  # 1 := 50 : 50
    dir1 = Path(UPSAMPLED_DATA_PATH)
    dir2 = Path(SYNTHETIC_DATA_PATH)

    map1 = UPSAMPLED_DATA_PATH + r"\Zuordnung.xlsx"
    map2 = SYNTHETIC_DATA_PATH + r"\Zuordnung.xlsx"

    output = Path(SAMPLED_TRAIN_DATA_PATH)
    output.mkdir(parents=True, exist_ok=True)
    for f in output.glob("*"):
        if f.is_file():
            f.unlink()
    # Load mappings
    df1 = pd.read_excel(map1, dtype={"file": str}).set_index("file")
    df2 = pd.read_excel(map2, dtype={"file": str}).set_index("file")

    # List image files (jpg/jpeg)
    imgs1 = [
        p
        for p in dir1.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    ]
    imgs2 = [
        p
        for p in dir2.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    ]

    min_k = min(len(imgs1), len(imgs2))
    sample_k2 = int(min_k / ratio_real_data)
    sampled1 = random.sample(imgs1, k=min_k)
    sampled2 = random.sample(imgs2, k=sample_k2)

    # Copy & build new mapping
    # before the loop, make sure output exists
    import subprocess

    # … inside sample_and_merge(), before the loop:
    output.mkdir(parents=True, exist_ok=True)

    new_rows = []
    for src in sampled1 + sampled2:
        stem = src.stem
        label = df1.at[stem, "label"] if src.parent == dir1 else df2.at[stem, "label"]
        dest = output / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)

        # 1) First, try the normal shutil.copy
        try:
            shutil.copy(str(src), str(dest))
        except OSError as e1:
            print(f"⚠️ shutil.copy failed for {src.name}: {e1}")

            # 2) Fallback: pure-Python read/write
            try:
                data = src.read_bytes()
                dest.write_bytes(data)
            except Exception as e2:
                print(f"   ↪️  pure-python I/O failed: {e2}")

                # 3) Final fallback: invoke PowerShell's Copy-Item, which
                #    often succeeds on OneDrive placeholders
                try:
                    subprocess.run(
                        [
                            "powershell",
                            "-NoProfile",
                            "-Command",
                            f"Copy-Item -LiteralPath '{str(src)}' "
                            f"-Destination '{str(dest)}' -Force",
                        ],
                        check=True,
                    )
                except Exception as e3:
                    print(f"   ❌ PowerShell copy also failed: {e3}")
                    print(f"   Skipping {src.name} entirely.")
                    continue

        new_rows.append({"file": stem, "label": label})

    # Save the merged mapping
    out_map = pd.DataFrame(new_rows)
    out_map.to_excel(output / "Zuordnung.xlsx", index=False)
    print(
        f"Copied {len(sampled1)} from {dir1.name} and {len(sampled2)} from {dir2.name}"
    )
    print(f"Output directory: {output.resolve()}")
    print(f"New mapping written to {output/'Zuordnung.xlsx'}")


if __name__ == "__main__":
    sample()
    upsample_sampled_dir()
    # sample_and_merge()
