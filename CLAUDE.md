# CLAUDE.md

## Project Overview

Diffusion Font Binarize는 Stable Diffusion 기반으로 PNG 폰트 이미지를 깨끗한 1-bit BMP로 변환하는 프로젝트입니다. 기존 U-Net 모델(97.57% 정확도)을 개선하여 99%+ 정확도를 목표로 합니다.

## Key Concept: Convergence Training

핵심 아이디어는 **수렴 학습**입니다:
- 동일한 원본 PNG에서 31개의 서로 다른 threshold(115-145)로 이진화
- 모든 threshold 이미지가 **동일한 깨끗한 BMP**로 수렴해야 함
- 이것은 생성이 아닌 **디노이징/수렴** 작업임

## Development Environment

RTX 5090 (32GB VRAM) + CUDA 12.8+ 필요

```bash
# PyTorch nightly 설치 (RTX 5090 지원)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

## Project Structure

```
diffusion_font_binarize/
├── training_data/
│   ├── input/       # 8,959개 (31 threshold × 289 이미지)
│   ├── condition/   # 289개 (원본 grayscale)
│   └── target/      # 289개 (깨끗한 BMP 정답)
├── data/font_dataset.py         # PyTorch Dataset
├── models/losses.py             # 커스텀 손실함수
├── training/train.py            # 학습 스크립트
├── inference/
│   ├── binarizer.py             # 단일 파일 추론
│   ├── batch_convert.py         # 배치 변환
│   └── evaluate.py              # 정확도 평가
└── configs/train_config.yaml    # 학습 설정
```

## Running

```bash
# 학습
python training/train.py --data-dir training_data --output-dir output

# 추론
python inference/binarizer.py -i input.png -o output.bmp -c output/checkpoints/best_model

# 평가
python inference/evaluate.py -c output/checkpoints/best_model --png-dir sample/LG_PNG_125 --bmp-dir sample/LG_BMP_125
```

## Training Data Generation

원본 데이터 위치: `c:\AI\DEV\Tools\bmp_font_optimize\sample\`
- LG_PNG_125: 원본 PNG
- LG_BMP_125: 정답 BMP

데이터 재생성:
```bash
python prepare_training_data.py
```

## Model Architecture

- Base: Stable Diffusion v1.5 (512x512)
- VAE: 고정 (학습 안함)
- U-Net: 학습 대상
- Scheduler: DDIM (20 steps, deterministic)

## Technical Notes

- encoder_hidden_states 차원: 768 (SD 1.5 기준)
- Mixed precision: bf16
- Gradient checkpointing 사용
- Timestep 범위: 50-500 (너무 강한 노이즈 제외)
