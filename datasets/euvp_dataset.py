import os
from pathlib import Path
import random
import torch.utils.data as data
from PIL import Image
import torchvision.transforms as transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def _is_img(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS

def _list_imgs(dir_path: Path):
    files = [p for p in dir_path.iterdir() if p.is_file() and _is_img(p)]
    files.sort(key=lambda x: x.name)
    return files

class EUVPPairedDataset(data.Dataset):
    def __init__(
        self,
        train_dataset,
        crop_size,
        subset="underwater_imagenet",
        mode="train",
        valid_ratio=0.1,
        split_seed=0
    ):
        self.root = Path(train_dataset)
        self.crop_size = crop_size
        self.subset = subset
        self.mode = mode.lower()
        self.valid_ratio = float(valid_ratio)
        self.split_seed = int(split_seed)


        if self.mode in ["valid", "val", "test"]:
            base = self.root / "test_samples"
            self.a_dir = base / "trainA"
            self.b_dir = base / "trainB"
        else:
            base = self.root / "Paired" / self.subset
            self.a_dir = base / "trainA"
            self.b_dir = base / "trainB"
        if not self.a_dir.exists():
            raise FileNotFoundError(f"trainA not found: {self.a_dir}")
        if not self.b_dir.exists():
            raise FileNotFoundError(f"trainB not found: {self.b_dir}")


        a_names = {p.name for p in _list_imgs(self.a_dir)}
        b_names = {p.name for p in _list_imgs(self.b_dir)}
        names = sorted(list(a_names.intersection(b_names)))
        if len(names) == 0:
            raise RuntimeError(
                f"No paired images found (same filenames) between:\n"
                f"  {self.a_dir}\n  {self.b_dir}"
            )


        if self.valid_ratio <= 0.0:
            self.filenames = names
        else:
            rng = random.Random(self.split_seed)
            names_shuf = names.copy()
            rng.shuffle(names_shuf)
            n_valid = max(1, int(len(names_shuf) * self.valid_ratio))
            valid_names = names_shuf[:n_valid]
            train_names = names_shuf[n_valid:]

            if self.mode == "train":
                self.filenames = train_names
            elif self.mode in ["valid", "val", "test"]:
                self.filenames = valid_names
            else:
                raise ValueError(f"Unknown mode={mode}, use train/valid")

        self.transform = transforms.Compose([
            transforms.Resize((self.crop_size, self.crop_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        in_path = self.a_dir / name
        gt_path = self.b_dir / name

        in_img = Image.open(in_path).convert("RGB")
        gt_img = Image.open(gt_path).convert("RGB")

        return {
            "in_img": self.transform(in_img),
            "label": self.transform(gt_img),
            "filename": name,
            "raw_hw": (in_img.height, in_img.width),
        }

def _list_imgs_recursive(dir_path: Path):
    files = [p for p in dir_path.rglob("*") if p.is_file() and _is_img(p)]
    files.sort(key=lambda x: str(x))
    return files

class EUVPUnpairedDataset(data.Dataset):
    def __init__(self, root, crop_size, mode="test"):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.mode = mode.lower()

        if not self.root.exists():
            raise FileNotFoundError(f"Unpaired root not found: {self.root}")

        self.files = _list_imgs_recursive(self.root)
        if len(self.files) == 0:
            raise RuntimeError(f"No images found under: {self.root}")

        self.transform = transforms.Compose([
            transforms.Resize((self.crop_size, self.crop_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        img = Image.open(p).convert("RGB")

        return {
            "in_img": self.transform(img),
            "filename": p.name,
            "raw_hw": (img.height, img.width),
        }
