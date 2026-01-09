#!/usr/bin/env python
"""
Diffusion Font Binarizer - Inference Pipeline

결정론적 DDIM 추론으로 PNG를 깨끗한 BMP로 변환.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple, Union
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDIMScheduler
)

# 프로젝트 모듈
sys.path.insert(0, str(Path(__file__).parent.parent))


class DiffusionBinarizer:
    """
    디퓨전 기반 폰트 이진화 추론 클래스.

    학습된 U-Net으로 threshold 이진화된 이미지를 깨끗한 BMP로 변환.
    """

    def __init__(
        self,
        checkpoint_path: str,
        pretrained_model: str = "stabilityai/stable-diffusion-2-1-base",
        device: str = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.0,  # 무조건 생성 (가이던스 불필요)
        threshold: int = 130,  # 입력 이진화 threshold
        seed: int = 42
    ):
        """
        Args:
            checkpoint_path: 학습된 U-Net 체크포인트 경로
            pretrained_model: 기본 SD 모델 (VAE용)
            device: 디바이스 (None이면 자동 감지)
            num_inference_steps: DDIM 추론 스텝 수 (20 권장)
            guidance_scale: 가이던스 스케일 (1.0 = 무조건)
            threshold: 입력 이진화 threshold (115-145)
            seed: 결정론적 생성을 위한 시드
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.threshold = threshold
        self.seed = seed
        self.target_size = 512  # SD 네이티브 크기

        print(f"Device: {self.device}")
        print(f"Inference steps: {num_inference_steps}")
        print(f"Threshold: {threshold}")

        self._load_models(checkpoint_path, pretrained_model)

    def _load_models(self, checkpoint_path: str, pretrained_model: str):
        """모델 로드"""
        print(f"\n모델 로딩...")

        # VAE (사전학습된 것 사용)
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model,
            subfolder="vae"
        ).to(self.device)
        self.vae.eval()

        # U-Net (학습된 체크포인트)
        unet_path = Path(checkpoint_path) / "unet"
        if unet_path.exists():
            self.unet = UNet2DConditionModel.from_pretrained(unet_path).to(self.device)
        else:
            # 전체 체크포인트에서 로드
            self.unet = UNet2DConditionModel.from_pretrained(
                pretrained_model,
                subfolder="unet"
            ).to(self.device)
            # 학습된 가중치 로드
            state_dict = torch.load(
                Path(checkpoint_path) / "unet" / "diffusion_pytorch_model.bin",
                map_location=self.device
            )
            self.unet.load_state_dict(state_dict)

        self.unet.eval()

        # DDIM 스케줄러 (결정론적)
        self.scheduler = DDIMScheduler.from_pretrained(
            pretrained_model,
            subfolder="scheduler"
        )
        self.scheduler.set_timesteps(self.num_inference_steps)

        print(f"  VAE latent channels: {self.vae.config.latent_channels}")
        print(f"  DDIM timesteps: {len(self.scheduler.timesteps)}")

    def center_pad(
        self,
        image: np.ndarray,
        pad_value: int = 255
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        이미지를 512x512로 중앙 패딩.

        Returns:
            (패딩된 이미지, (top, bottom, left, right) 패딩 크기)
        """
        h, w = image.shape[:2]
        target = self.target_size

        if h > target or w > target:
            # 크기 초과시 축소 (희박한 경우)
            scale = min(target / h, target / w)
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w

        pad_h = target - h
        pad_w = target - w

        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        if len(image.shape) == 2:
            padded = np.pad(
                image,
                ((top, bottom), (left, right)),
                constant_values=pad_value
            )
        else:
            padded = np.pad(
                image,
                ((top, bottom), (left, right), (0, 0)),
                constant_values=pad_value
            )

        return padded, (top, bottom, left, right)

    def unpad(
        self,
        image: np.ndarray,
        padding: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """패딩 제거"""
        top, bottom, left, right = padding
        h, w = image.shape[:2]

        end_h = h - bottom if bottom > 0 else h
        end_w = w - right if right > 0 else w

        return image[top:end_h, left:end_w]

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        이미지 전처리: numpy -> tensor, [0,255] -> [-1,1]
        """
        # Grayscale -> RGB (3채널 복제)
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)

        # [0, 255] -> [0, 1] -> [-1, 1]
        image = image.astype(np.float32) / 255.0
        image = image * 2.0 - 1.0

        # (H, W, C) -> (C, H, W) -> (1, C, H, W)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device)

    def postprocess(self, tensor: torch.Tensor) -> np.ndarray:
        """
        텐서 후처리: tensor -> numpy, [-1,1] -> [0,255]
        """
        # [-1, 1] -> [0, 1]
        tensor = (tensor + 1.0) / 2.0
        tensor = tensor.clamp(0, 1)

        # (1, C, H, W) -> (H, W, C)
        image = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

        # RGB -> Grayscale (평균)
        if image.shape[-1] == 3:
            image = image.mean(axis=-1)

        # [0, 1] -> [0, 255]
        image = (image * 255).astype(np.uint8)

        return image

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """이미지를 latent space로 인코딩"""
        latents = self.vae.encode(image).latent_dist.sample()
        latents = latents * self.vae.config.scaling_factor
        return latents

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latent를 이미지로 디코딩"""
        latents = latents / self.vae.config.scaling_factor
        image = self.vae.decode(latents).sample
        return image

    @torch.no_grad()
    def binarize(
        self,
        image: Union[str, np.ndarray],
        return_intermediate: bool = False
    ) -> Union[np.ndarray, dict]:
        """
        이미지 이진화 수행.

        Args:
            image: 입력 이미지 경로 또는 numpy 배열
            return_intermediate: 중간 결과 반환 여부

        Returns:
            이진화된 이미지 (H, W), 값 0 또는 255
            또는 return_intermediate=True인 경우 딕셔너리
        """
        # 이미지 로드
        if isinstance(image, str):
            img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"이미지를 찾을 수 없음: {image}")
        else:
            img = image.copy()
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        original_shape = img.shape

        # 1. 패딩 (512x512)
        padded, padding_info = self.center_pad(img, pad_value=255)

        # 2. Threshold 이진화 (입력)
        thresholded = ((padded > self.threshold).astype(np.uint8)) * 255

        # 3. 전처리
        input_tensor = self.preprocess(thresholded)
        condition_tensor = self.preprocess(padded)

        # 4. VAE 인코딩
        input_latents = self.encode(input_tensor)
        condition_latents = self.encode(condition_tensor)

        # 5. 조건 준비 (cross-attention용)
        encoder_hidden_states = condition_latents.flatten(2).permute(0, 2, 1)
        if encoder_hidden_states.shape[-1] != 1024:
            encoder_hidden_states = F.adaptive_avg_pool1d(
                encoder_hidden_states.permute(0, 2, 1), 77
            ).permute(0, 2, 1)
            encoder_hidden_states = F.pad(
                encoder_hidden_states,
                (0, 1024 - encoder_hidden_states.shape[-1])
            )

        # 6. 결정론적 시드 설정
        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        # 7. 노이즈 추가 (가장 강한 노이즈부터 시작)
        noise = torch.randn(
            input_latents.shape,
            generator=generator,
            device=self.device,
            dtype=input_latents.dtype
        )

        # 입력 latent에 노이즈 추가
        latents = self.scheduler.add_noise(
            input_latents,
            noise,
            self.scheduler.timesteps[0:1]
        )

        # 8. DDIM 디노이징
        for t in self.scheduler.timesteps:
            noise_pred = self.unet(
                latents,
                t,
                encoder_hidden_states=encoder_hidden_states
            ).sample

            latents = self.scheduler.step(
                noise_pred,
                t,
                latents,
                generator=generator
            ).prev_sample

        # 9. 디코딩
        output = self.decode(latents)

        # 10. 후처리
        output_image = self.postprocess(output)

        # 11. 언패딩
        unpadded = self.unpad(output_image, padding_info)

        # 12. 이진화 (최종)
        binary = ((unpadded > 127).astype(np.uint8)) * 255

        if return_intermediate:
            return {
                'input': img,
                'padded': padded,
                'thresholded': thresholded,
                'output': unpadded,
                'binary': binary
            }

        return binary

    def save_bmp(
        self,
        image: np.ndarray,
        output_path: str,
        force_1bit: bool = True
    ):
        """
        1-bit BMP로 저장.

        Args:
            image: 이진 이미지 (값 0 또는 255)
            output_path: 출력 경로
            force_1bit: 1-bit 모노크롬 BMP 강제 여부
        """
        if force_1bit:
            # 1-bit BMP 생성
            h, w = image.shape
            binary = (image > 127).astype(np.uint8)

            # BMP 헤더
            row_size = ((w + 31) // 32) * 4  # 4바이트 정렬
            pixel_data_size = row_size * h
            file_size = 62 + pixel_data_size  # 헤더 + 팔레트 + 픽셀

            with open(output_path, 'wb') as f:
                # BMP 파일 헤더 (14 bytes)
                f.write(b'BM')
                f.write(file_size.to_bytes(4, 'little'))
                f.write((0).to_bytes(4, 'little'))  # Reserved
                f.write((62).to_bytes(4, 'little'))  # Offset to pixel data

                # DIB 헤더 (40 bytes)
                f.write((40).to_bytes(4, 'little'))  # Header size
                f.write(w.to_bytes(4, 'little', signed=True))
                f.write(h.to_bytes(4, 'little', signed=True))
                f.write((1).to_bytes(2, 'little'))   # Planes
                f.write((1).to_bytes(2, 'little'))   # Bits per pixel
                f.write((0).to_bytes(4, 'little'))   # Compression
                f.write(pixel_data_size.to_bytes(4, 'little'))
                f.write((2835).to_bytes(4, 'little'))  # X pixels per meter
                f.write((2835).to_bytes(4, 'little'))  # Y pixels per meter
                f.write((2).to_bytes(4, 'little'))   # Colors used
                f.write((2).to_bytes(4, 'little'))   # Important colors

                # 팔레트 (8 bytes: 검정 + 흰색)
                f.write(bytes([0, 0, 0, 0]))      # Black
                f.write(bytes([255, 255, 255, 0]))  # White

                # 픽셀 데이터 (아래에서 위로)
                for y in range(h - 1, -1, -1):
                    row_bits = []
                    for x in range(w):
                        row_bits.append(binary[y, x])

                    # 비트 패킹
                    row_bytes = bytearray(row_size)
                    for i, bit in enumerate(row_bits):
                        byte_idx = i // 8
                        bit_idx = 7 - (i % 8)
                        if bit:
                            row_bytes[byte_idx] |= (1 << bit_idx)

                    f.write(row_bytes)
        else:
            # OpenCV로 일반 저장
            cv2.imwrite(output_path, image)


def main():
    parser = argparse.ArgumentParser(description='Diffusion font binarization inference')
    parser.add_argument('--input', '-i', type=str, required=True, help='입력 PNG 경로')
    parser.add_argument('--output', '-o', type=str, default=None, help='출력 BMP 경로')
    parser.add_argument('--checkpoint', '-c', type=str, required=True, help='체크포인트 경로')
    parser.add_argument('--steps', type=int, default=20, help='DDIM 스텝 수')
    parser.add_argument('--threshold', type=int, default=130, help='입력 이진화 threshold')
    parser.add_argument('--seed', type=int, default=42, help='랜덤 시드')
    parser.add_argument('--visualize', action='store_true', help='중간 결과 시각화')

    args = parser.parse_args()

    # 출력 경로 기본값
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.with_suffix('.bmp'))

    # 추론
    binarizer = DiffusionBinarizer(
        checkpoint_path=args.checkpoint,
        num_inference_steps=args.steps,
        threshold=args.threshold,
        seed=args.seed
    )

    if args.visualize:
        results = binarizer.binarize(args.input, return_intermediate=True)

        # 시각화 저장
        vis_dir = Path(args.output).parent / "visualization"
        vis_dir.mkdir(exist_ok=True)

        cv2.imwrite(str(vis_dir / "1_input.png"), results['input'])
        cv2.imwrite(str(vis_dir / "2_padded.png"), results['padded'])
        cv2.imwrite(str(vis_dir / "3_thresholded.png"), results['thresholded'])
        cv2.imwrite(str(vis_dir / "4_output.png"), results['output'])
        cv2.imwrite(str(vis_dir / "5_binary.png"), results['binary'])

        binary = results['binary']
        print(f"시각화 저장: {vis_dir}")
    else:
        binary = binarizer.binarize(args.input)

    # BMP 저장
    binarizer.save_bmp(binary, args.output)
    print(f"출력 저장: {args.output}")


if __name__ == "__main__":
    main()
