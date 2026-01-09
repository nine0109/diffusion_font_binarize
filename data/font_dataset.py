"""
PyTorch Dataset for diffusion-based font binarization.

학습 데이터 구조:
  training_data/
    input/      # threshold 적용된 이진 PNG (노이즈 입력) - 8959개
    condition/  # 원본 grayscale PNG (조건 입력) - 289개
    target/     # 깨끗한 BMP (목표 출력) - 289개
"""

import os
import re
import random
from typing import Optional, Tuple, List, Dict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2


class FontBinarizationDataset(Dataset):
    """
    디퓨전 학습용 폰트 이진화 데이터셋.

    각 샘플은 (input, condition, target) 쌍을 반환:
    - input: threshold 적용된 이진 이미지 (노이즈가 있는 입력)
    - condition: 원본 grayscale 이미지 (조건)
    - target: 깨끗한 BMP 이미지 (목표)
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        val_ratio: float = 0.1,
        seed: int = 42,
        augment: bool = True,
        image_size: int = 512
    ):
        """
        Args:
            data_dir: 학습 데이터 폴더 경로 (training_data/)
            split: 'train' 또는 'val'
            val_ratio: 검증 데이터 비율
            seed: 랜덤 시드
            augment: 데이터 증강 적용 여부
            image_size: 이미지 크기 (이미 패딩됨)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment and split == 'train'
        self.image_size = image_size

        self.input_dir = self.data_dir / "input"
        self.condition_dir = self.data_dir / "condition"
        self.target_dir = self.data_dir / "target"

        # 입력 파일 목록 수집
        self.input_files = sorted(os.listdir(self.input_dir))

        # 파일명에서 기본 이름과 threshold 추출
        # 형식: {base_name}_thresh{threshold}.png
        self.samples = []
        pattern = re.compile(r'(.+)_thresh(\d+)\.png')

        for filename in self.input_files:
            match = pattern.match(filename)
            if match:
                base_name = match.group(1)
                threshold = int(match.group(2))
                self.samples.append({
                    'input_file': filename,
                    'base_name': base_name,
                    'threshold': threshold
                })

        # Train/Val 분할 (base_name 기준으로 분할)
        unique_bases = list(set(s['base_name'] for s in self.samples))
        random.seed(seed)
        random.shuffle(unique_bases)

        n_val = int(len(unique_bases) * val_ratio)
        if split == 'val':
            val_bases = set(unique_bases[:n_val])
            self.samples = [s for s in self.samples if s['base_name'] in val_bases]
        else:
            train_bases = set(unique_bases[n_val:])
            self.samples = [s for s in self.samples if s['base_name'] in train_bases]

        print(f"[{split}] 로드된 샘플: {len(self.samples)}개")
        print(f"  - 고유 이미지: {len(set(s['base_name'] for s in self.samples))}개")
        print(f"  - Threshold 범위: {min(s['threshold'] for s in self.samples)} ~ {max(s['threshold'] for s in self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # 파일 경로
        input_path = self.input_dir / sample['input_file']
        condition_path = self.condition_dir / f"{sample['base_name']}_condition.png"
        target_path = self.target_dir / f"{sample['base_name']}_target.png"

        # 이미지 로드 (grayscale)
        input_img = self._load_image(input_path)
        condition_img = self._load_image(condition_path)
        target_img = self._load_image(target_path)

        # 데이터 증강 (train만)
        if self.augment:
            input_img, condition_img, target_img = self._augment(
                input_img, condition_img, target_img
            )

        # 정규화: [0, 255] -> [0, 1]
        input_tensor = torch.from_numpy(input_img.astype(np.float32) / 255.0).unsqueeze(0)
        condition_tensor = torch.from_numpy(condition_img.astype(np.float32) / 255.0).unsqueeze(0)
        target_tensor = torch.from_numpy(target_img.astype(np.float32) / 255.0).unsqueeze(0)

        return {
            'input': input_tensor,           # (1, H, W) - threshold 이진화
            'condition': condition_tensor,   # (1, H, W) - 원본 grayscale
            'target': target_tensor,         # (1, H, W) - 깨끗한 BMP
            'base_name': sample['base_name'],
            'threshold': sample['threshold']
        }

    def _load_image(self, path: Path) -> np.ndarray:
        """이미지 로드 (grayscale)"""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"이미지를 찾을 수 없음: {path}")
        return img

    def _augment(
        self,
        input_img: np.ndarray,
        condition_img: np.ndarray,
        target_img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        데이터 증강 (세 이미지에 동일하게 적용)
        """
        # 수평 뒤집기 (50%)
        if random.random() < 0.5:
            input_img = np.fliplr(input_img).copy()
            condition_img = np.fliplr(condition_img).copy()
            target_img = np.fliplr(target_img).copy()

        # 수직 뒤집기 (30%)
        if random.random() < 0.3:
            input_img = np.flipud(input_img).copy()
            condition_img = np.flipud(condition_img).copy()
            target_img = np.flipud(target_img).copy()

        return input_img, condition_img, target_img


class FontBinarizationDatasetRGB(FontBinarizationDataset):
    """
    RGB 3채널 출력 데이터셋 (Stable Diffusion용).

    Grayscale을 3채널로 복제하여 SD의 RGB 입력에 맞춤.
    """

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = super().__getitem__(idx)

        # 1채널 -> 3채널 복제
        input_rgb = sample['input'].repeat(3, 1, 1)         # (3, H, W)
        condition_rgb = sample['condition'].repeat(3, 1, 1)  # (3, H, W)
        target_rgb = sample['target'].repeat(3, 1, 1)       # (3, H, W)

        return {
            'input': input_rgb,
            'condition': condition_rgb,
            'target': target_rgb,
            'base_name': sample['base_name'],
            'threshold': sample['threshold']
        }


def create_dataloaders(
    data_dir: str,
    batch_size: int = 4,
    val_ratio: float = 0.1,
    num_workers: int = 4,
    rgb: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Train/Val 데이터로더 생성.

    Args:
        data_dir: 학습 데이터 폴더
        batch_size: 배치 크기
        val_ratio: 검증 데이터 비율
        num_workers: 데이터 로딩 워커 수
        rgb: RGB 3채널 출력 여부

    Returns:
        (train_loader, val_loader) 튜플
    """
    DatasetClass = FontBinarizationDatasetRGB if rgb else FontBinarizationDataset

    train_dataset = DatasetClass(
        data_dir=data_dir,
        split='train',
        val_ratio=val_ratio,
        augment=True
    )

    val_dataset = DatasetClass(
        data_dir=data_dir,
        split='val',
        val_ratio=val_ratio,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # 테스트
    data_dir = "c:/AI/DEV/Tools/diffusion_font_binarize/training_data"

    print("=== Dataset 테스트 ===\n")

    # Grayscale 데이터셋
    print("1. Grayscale Dataset:")
    train_ds = FontBinarizationDataset(data_dir, split='train')
    val_ds = FontBinarizationDataset(data_dir, split='val')

    sample = train_ds[0]
    print(f"  Input shape: {sample['input'].shape}")
    print(f"  Condition shape: {sample['condition'].shape}")
    print(f"  Target shape: {sample['target'].shape}")
    print(f"  Base name: {sample['base_name']}")
    print(f"  Threshold: {sample['threshold']}")

    # RGB 데이터셋
    print("\n2. RGB Dataset:")
    train_ds_rgb = FontBinarizationDatasetRGB(data_dir, split='train')
    sample_rgb = train_ds_rgb[0]
    print(f"  Input shape: {sample_rgb['input'].shape}")
    print(f"  Condition shape: {sample_rgb['condition'].shape}")
    print(f"  Target shape: {sample_rgb['target'].shape}")

    # 데이터로더
    print("\n3. DataLoader 테스트:")
    train_loader, val_loader = create_dataloaders(data_dir, batch_size=4, rgb=True)
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")

    batch = next(iter(train_loader))
    print(f"  Batch input shape: {batch['input'].shape}")
    print(f"  Batch target shape: {batch['target'].shape}")
