import os
from typing import List, Tuple, Dict, Optional

import albumentations as A
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.JPG', '.JPEG', '.PNG', '.BMP')


def is_image_file(filename: str) -> bool:
    return filename.endswith(IMG_EXTENSIONS)


def list_image_files(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Directory not found: {folder}")
    return [f for f in os.listdir(folder) if is_image_file(f)]


def build_paired_paths(input_dir: str, target_dir: str) -> List[Tuple[str, str, str]]:
    input_files = set(list_image_files(input_dir))
    target_files = set(list_image_files(target_dir))

    common_files = sorted(input_files & target_files)

    if len(common_files) == 0:
        raise RuntimeError(
            f"No matched image pairs found.\n"
            f"input_dir: {input_dir}\n"
            f"target_dir: {target_dir}"
        )

    only_input = sorted(input_files - target_files)
    only_target = sorted(target_files - input_files)

    if len(only_input) > 0:
        print(f"[Warning] {len(only_input)} files only in input_dir, ignored.")
        print(f"          examples: {only_input[:5]}")
    if len(only_target) > 0:
        print(f"[Warning] {len(only_target)} files only in target_dir, ignored.")
        print(f"          examples: {only_target[:5]}")

    pairs = []
    for name in common_files:
        inp_path = os.path.join(input_dir, name)
        tar_path = os.path.join(target_dir, name)
        pairs.append((inp_path, tar_path, name))

    return pairs


class UWBenchmarkPairedDataset(Dataset):

    def __init__(
        self,
        input_dir: str,
        target_dir: str,
        mode: str = 'train',
        crop_size: int = 256,
        ori: bool = False,
    ):
        super().__init__()

        assert mode in ['train', 'valid', 'test'], f"Unsupported mode: {mode}"

        self.input_dir = input_dir
        self.target_dir = target_dir
        self.mode = mode
        self.crop_size = crop_size
        self.ori = ori

        self.samples = build_paired_paths(self.input_dir, self.target_dir)

        if self.mode == 'train':
            self.transform = A.Compose(
                [
                    A.Flip(p=0.3),
                    A.RandomRotate90(p=0.3),
                    A.Rotate(limit=30, p=0.3),
                    A.Transpose(p=0.3),
                    A.RandomResizedCrop(
                        height=crop_size,
                        width=crop_size,
                        scale=(0.8, 1.0),
                        ratio=(0.75, 1.3333),
                        p=1.0
                    ),
                ],
                additional_targets={'target': 'image'}
            )
        else:
            if self.ori:
                self.transform = A.Compose(
                    [
                        A.NoOp(),
                    ],
                    additional_targets={'target': 'image'}
                )
            else:
                self.transform = A.Compose(
                    [
                        A.Resize(height=crop_size, width=crop_size),
                    ],
                    additional_targets={'target': 'image'}
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        inp_path, tar_path, filename = self.samples[index]

        inp_img = Image.open(inp_path).convert('RGB')
        tar_img = Image.open(tar_path).convert('RGB')

        inp_img = np.array(inp_img)
        tar_img = np.array(tar_img)

        transformed = self.transform(image=inp_img, target=tar_img)

        inp_tensor = to_tensor(transformed['image'])
        tar_tensor = to_tensor(transformed['target'])

        return {
            'in_img': inp_tensor,
            'label': tar_tensor,
            'filename': filename
        }


class UWBenchmarkTrainDataset(UWBenchmarkPairedDataset):

    def __init__(self, root: str, crop_size: int = 256):
        input_dir = os.path.join(root, 'train', 'input')
        target_dir = os.path.join(root, 'train', 'target')
        super().__init__(
            input_dir=input_dir,
            target_dir=target_dir,
            mode='train',
            crop_size=crop_size,
            ori=False
        )


class UWBenchmarkPairedTestDataset(UWBenchmarkPairedDataset):

    def __init__(self, dataset_dir: str, crop_size: int = 256, ori: bool = False):
        input_dir = os.path.join(dataset_dir, 'input')
        target_dir = os.path.join(dataset_dir, 'target')
        super().__init__(
            input_dir=input_dir,
            target_dir=target_dir,
            mode='test',
            crop_size=crop_size,
            ori=ori
        )


def build_ref_test_datasets(ref_root: str, crop_size: int = 256, ori: bool = False):
    if not os.path.isdir(ref_root):
        raise FileNotFoundError(f"ref_root not found: {ref_root}")

    subdirs = []
    for name in sorted(os.listdir(ref_root)):
        path = os.path.join(ref_root, name)
        if os.path.isdir(path):
            input_dir = os.path.join(path, 'input')
            target_dir = os.path.join(path, 'target')
            if os.path.isdir(input_dir) and os.path.isdir(target_dir):
                subdirs.append(path)

    if len(subdirs) == 0:
        raise RuntimeError(f"No valid paired test subsets found in: {ref_root}")

    datasets = []
    for subdir in subdirs:
        print(f"[Info] Add ref test subset: {subdir}")
        datasets.append(UWBenchmarkPairedTestDataset(subdir, crop_size=crop_size, ori=ori))

    return datasets
