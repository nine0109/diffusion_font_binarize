#!/usr/bin/env python
"""
Diffusion Font Binarization - Training Script

Stable Diffusion 2.1을 파인튜닝하여 폰트 이진화 수행.
목표: 다양한 threshold 이진화 입력을 하나의 깨끗한 BMP로 수렴.
"""

import os
import sys
import argparse
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

# Hugging Face
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    DDIMScheduler
)
from diffusers.optimization import get_scheduler
from accelerate import Accelerator
from accelerate.utils import set_seed

# 프로젝트 모듈
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.font_dataset import create_dataloaders, FontBinarizationDatasetRGB
from models.losses import DiffusionBinarizationLoss


class FontBinarizationTrainer:
    """
    디퓨전 기반 폰트 이진화 트레이너.

    Stable Diffusion의 VAE + U-Net 구조 사용.
    텍스트 인코더는 사용하지 않음 (조건은 이미지로 제공).
    """

    def __init__(
        self,
        config_path: str = None,
        pretrained_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        output_dir: str = "output",
        data_dir: str = "training_data",
        learning_rate: float = 1e-5,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        max_steps: int = 50000,
        save_steps: int = 5000,
        eval_steps: int = 1000,
        mixed_precision: str = "bf16",
        seed: int = 42
    ):
        self.pretrained_model = pretrained_model
        self.output_dir = Path(output_dir)
        self.data_dir = Path(data_dir)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_steps = max_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.mixed_precision = mixed_precision
        self.seed = seed

        # Config 로드
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                self._apply_config(config)

        # 출력 디렉토리 생성
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Accelerator 초기화
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            log_with="tensorboard",
            project_dir=str(self.log_dir)
        )

        set_seed(self.seed)

        self.device = self.accelerator.device
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.mixed_precision}")

    def _apply_config(self, config: dict):
        """Config 파일에서 설정 적용"""
        if 'training' in config:
            t = config['training']
            self.learning_rate = t.get('learning_rate', self.learning_rate)
            self.max_steps = t.get('max_steps', self.max_steps)
            self.save_steps = t.get('save_steps', self.save_steps)
            self.eval_steps = t.get('eval_steps', self.eval_steps)
            self.gradient_accumulation_steps = t.get('gradient_accumulation_steps', self.gradient_accumulation_steps)
            self.mixed_precision = t.get('mixed_precision', self.mixed_precision)

        if 'data' in config:
            d = config['data']
            self.batch_size = d.get('batch_size', self.batch_size)

        if 'model' in config:
            m = config['model']
            self.pretrained_model = m.get('pretrained_model', self.pretrained_model)

    def setup_models(self):
        """모델 초기화"""
        print(f"\n모델 로딩: {self.pretrained_model}")

        # VAE (고정, 학습 안함)
        self.vae = AutoencoderKL.from_pretrained(
            self.pretrained_model,
            subfolder="vae"
        )
        self.vae.requires_grad_(False)
        self.vae.eval()

        # U-Net (학습 대상)
        self.unet = UNet2DConditionModel.from_pretrained(
            self.pretrained_model,
            subfolder="unet"
        )

        # Gradient checkpointing으로 메모리 절약
        self.unet.enable_gradient_checkpointing()

        # 노이즈 스케줄러
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.pretrained_model,
            subfolder="scheduler"
        )

        # 추론용 스케줄러 (DDIM - 빠른 샘플링)
        self.inference_scheduler = DDIMScheduler.from_pretrained(
            self.pretrained_model,
            subfolder="scheduler"
        )

        print(f"  VAE latent channels: {self.vae.config.latent_channels}")
        print(f"  U-Net in_channels: {self.unet.config.in_channels}")
        print(f"  Noise scheduler: {self.noise_scheduler.config.num_train_timesteps} timesteps")

    def setup_data(self):
        """데이터로더 설정"""
        print(f"\n데이터 로딩: {self.data_dir}")

        self.train_loader, self.val_loader = create_dataloaders(
            data_dir=str(self.data_dir),
            batch_size=self.batch_size,
            val_ratio=0.1,
            num_workers=4,
            rgb=True  # SD는 RGB 입력
        )

        print(f"  Train batches: {len(self.train_loader)}")
        print(f"  Val batches: {len(self.val_loader)}")

    def setup_optimizer(self):
        """옵티마이저 설정"""
        self.optimizer = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01
        )

        # 스케줄러
        num_training_steps = self.max_steps
        num_warmup_steps = min(1000, num_training_steps // 10)

        self.lr_scheduler = get_scheduler(
            "cosine",
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        # 손실 함수
        self.criterion = DiffusionBinarizationLoss(
            diffusion_weight=1.0,
            reconstruction_weight=0.0,  # 초기에는 노이즈 예측에만 집중
            boundary_weight=0.0,
            dice_weight=0.0
        )

    def prepare_for_training(self):
        """Accelerator로 학습 준비"""
        self.unet, self.optimizer, self.train_loader, self.lr_scheduler = \
            self.accelerator.prepare(
                self.unet, self.optimizer, self.train_loader, self.lr_scheduler
            )

        self.vae.to(self.device)

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """이미지를 latent space로 인코딩"""
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        return latents

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Latent를 이미지로 디코딩"""
        latents = latents / self.vae.config.scaling_factor
        with torch.no_grad():
            images = self.vae.decode(latents).sample
        return images

    def train_step(self, batch: dict) -> dict:
        """단일 학습 스텝"""
        # 이미지 추출
        input_images = batch['input'].to(self.device)      # threshold 이진화
        target_images = batch['target'].to(self.device)    # 깨끗한 BMP
        condition_images = batch['condition'].to(self.device)  # 원본 grayscale

        # Latent space로 인코딩
        input_latents = self.encode_images(input_images)
        target_latents = self.encode_images(target_images)
        condition_latents = self.encode_images(condition_images)

        # 노이즈 생성
        noise = torch.randn_like(target_latents)

        # 랜덤 timestep (수렴 학습을 위해 중간 범위)
        batch_size = target_latents.shape[0]
        timesteps = torch.randint(
            50, 500,  # 너무 낮거나 높은 노이즈 제외
            (batch_size,),
            device=self.device,
            dtype=torch.long
        )

        # 노이즈 추가된 latent
        noisy_latents = self.noise_scheduler.add_noise(target_latents, noise, timesteps)

        # 조건: input_latents와 condition_latents 결합
        # U-Net의 cross-attention에 조건 제공
        # 여기서는 간단히 encoder_hidden_states로 condition 사용

        # Dummy encoder hidden states (텍스트 인코더 대신 조건 이미지 사용)
        # SD 2.1의 cross-attention 차원: 1024
        encoder_hidden_states = condition_latents.flatten(2).permute(0, 2, 1)  # (B, seq, dim)
        # 차원 맞추기 (SD 2.1: 1024)
        if encoder_hidden_states.shape[-1] != 768:
            # 간단한 projection (실제로는 더 정교한 방법 필요)
            encoder_hidden_states = F.adaptive_avg_pool1d(
                encoder_hidden_states.permute(0, 2, 1), 77
            ).permute(0, 2, 1)
            encoder_hidden_states = F.pad(encoder_hidden_states, (0, 768 - encoder_hidden_states.shape[-1]))

        # U-Net 예측
        noise_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states
        ).sample

        # 손실 계산
        losses = self.criterion(noise_pred, noise)

        return losses

    def train(self):
        """메인 학습 루프"""
        print("\n" + "=" * 60)
        print("학습 시작")
        print("=" * 60)

        self.setup_models()
        self.setup_data()
        self.setup_optimizer()
        self.prepare_for_training()

        # TensorBoard writer
        writer = SummaryWriter(str(self.log_dir))

        global_step = 0
        best_val_loss = float('inf')

        progress_bar = tqdm(
            total=self.max_steps,
            desc="Training",
            disable=not self.accelerator.is_main_process
        )

        self.unet.train()

        while global_step < self.max_steps:
            for batch in self.train_loader:
                with self.accelerator.accumulate(self.unet):
                    losses = self.train_step(batch)
                    loss = losses['total']

                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.unet.parameters(), 1.0)

                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                if self.accelerator.sync_gradients:
                    global_step += 1
                    progress_bar.update(1)

                    # 로깅
                    if global_step % 100 == 0:
                        writer.add_scalar('train/loss', loss.item(), global_step)
                        writer.add_scalar('train/lr', self.lr_scheduler.get_last_lr()[0], global_step)

                        progress_bar.set_postfix({
                            'loss': f"{loss.item():.4f}",
                            'lr': f"{self.lr_scheduler.get_last_lr()[0]:.2e}"
                        })

                    # 평가
                    if global_step % self.eval_steps == 0:
                        val_loss = self.evaluate()
                        writer.add_scalar('val/loss', val_loss, global_step)

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            self.save_checkpoint(f"best_model")
                            print(f"\n새로운 최고 모델! Val Loss: {val_loss:.4f}")

                    # 체크포인트 저장
                    if global_step % self.save_steps == 0:
                        self.save_checkpoint(f"step_{global_step}")

                    if global_step >= self.max_steps:
                        break

        progress_bar.close()
        writer.close()

        # 최종 저장
        self.save_checkpoint("final_model")
        print(f"\n학습 완료! Best Val Loss: {best_val_loss:.4f}")

    @torch.no_grad()
    def evaluate(self) -> float:
        """검증 세트 평가"""
        self.unet.eval()
        total_loss = 0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
            input_images = batch['input'].to(self.device)
            target_images = batch['target'].to(self.device)
            condition_images = batch['condition'].to(self.device)

            input_latents = self.encode_images(input_images)
            target_latents = self.encode_images(target_images)
            condition_latents = self.encode_images(condition_images)

            noise = torch.randn_like(target_latents)
            timesteps = torch.randint(50, 500, (target_latents.shape[0],), device=self.device)
            noisy_latents = self.noise_scheduler.add_noise(target_latents, noise, timesteps)

            encoder_hidden_states = condition_latents.flatten(2).permute(0, 2, 1)
            if encoder_hidden_states.shape[-1] != 768:
                encoder_hidden_states = F.adaptive_avg_pool1d(
                    encoder_hidden_states.permute(0, 2, 1), 77
                ).permute(0, 2, 1)
                encoder_hidden_states = F.pad(encoder_hidden_states, (0, 768 - encoder_hidden_states.shape[-1]))

            noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

            loss = F.mse_loss(noise_pred, noise)
            total_loss += loss.item()
            num_batches += 1

        self.unet.train()
        return total_loss / max(num_batches, 1)

    def save_checkpoint(self, name: str):
        """체크포인트 저장"""
        checkpoint_path = self.checkpoint_dir / name

        # U-Net 저장
        unwrapped_unet = self.accelerator.unwrap_model(self.unet)
        unwrapped_unet.save_pretrained(checkpoint_path / "unet")

        # 옵티마이저 상태 저장
        torch.save({
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict(),
        }, checkpoint_path / "optimizer.pt")

        print(f"체크포인트 저장: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='Train diffusion font binarization')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--data-dir', type=str, default='training_data')
    parser.add_argument('--output-dir', type=str, default='output')
    parser.add_argument('--max-steps', type=int, default=50000)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-5)

    args = parser.parse_args()

    trainer = FontBinarizationTrainer(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )

    trainer.train()


if __name__ == "__main__":
    main()
