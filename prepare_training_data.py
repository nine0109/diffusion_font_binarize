#!/usr/bin/env python
"""
학습 데이터 준비 스크립트

기존 PNG/BMP 쌍을 31개 threshold 레벨로 증강하여 실제 파일로 저장합니다.
이를 통해 학습 데이터를 직접 점검할 수 있습니다.

폴더 구조:
  training_data/
    input/      # threshold 적용된 이진 PNG (노이즈 입력)
    condition/  # 원본 grayscale PNG (조건 입력)
    target/     # 깨끗한 BMP (목표 출력)

파일명 형식:
  {원본이름}_thresh{threshold값}.png
  예: 0_frame1_thresh115.png, 0_frame1_thresh116.png, ...
"""

import os
import sys
import numpy as np
from PIL import Image
import cv2
from pathlib import Path

# 기존 프로젝트 경로 추가
ORIGINAL_PROJECT = "c:/AI/DEV/Tools/bmp_font_optimize"
sys.path.insert(0, ORIGINAL_PROJECT)

from ai_model.utils import find_matching_pairs, load_image_as_grayscale, load_bmp_as_binary


# 설정
THRESHOLD_RANGE = range(115, 146)  # 115 ~ 145 (31개)
TARGET_SIZE = 512  # SD 네이티브 크기
PAD_VALUE_WHITE = 255
PAD_VALUE_BLACK = 0


def center_pad(image: np.ndarray, target_size: int = 512, pad_value: int = 255) -> np.ndarray:
    """
    이미지를 중앙 정렬하고 여백을 추가하여 target_size x target_size로 만듭니다.
    스케일링 없이 원본 크기 유지.

    Args:
        image: 입력 이미지 (H, W) 또는 (H, W, C)
        target_size: 목표 크기
        pad_value: 패딩 값 (기본: 255 흰색)

    Returns:
        패딩된 이미지 (target_size, target_size) 또는 (target_size, target_size, C)
    """
    if len(image.shape) == 2:
        h, w = image.shape
        c = None
    else:
        h, w, c = image.shape

    # 이미지가 target_size보다 큰 경우 처리
    if h > target_size or w > target_size:
        # 중앙 크롭
        start_h = max(0, (h - target_size) // 2)
        start_w = max(0, (w - target_size) // 2)
        if c:
            image = image[start_h:start_h+target_size, start_w:start_w+target_size, :]
        else:
            image = image[start_h:start_h+target_size, start_w:start_w+target_size]
        h, w = min(h, target_size), min(w, target_size)

    # 패딩 계산
    pad_top = (target_size - h) // 2
    pad_bottom = target_size - h - pad_top
    pad_left = (target_size - w) // 2
    pad_right = target_size - w - pad_left

    if c:
        padded = np.full((target_size, target_size, c), pad_value, dtype=image.dtype)
        padded[pad_top:pad_top+h, pad_left:pad_left+w, :] = image
    else:
        padded = np.full((target_size, target_size), pad_value, dtype=image.dtype)
        padded[pad_top:pad_top+h, pad_left:pad_left+w] = image

    return padded


def apply_threshold(image: np.ndarray, threshold: int) -> np.ndarray:
    """
    grayscale 이미지에 threshold를 적용하여 이진 이미지 생성.

    Args:
        image: grayscale 이미지 (0-255)
        threshold: threshold 값 (0-255)

    Returns:
        이진 이미지 (0 또는 255)
    """
    return ((image > threshold).astype(np.uint8)) * 255


def prepare_training_data(
    png_dir: str,
    bmp_dir: str,
    output_dir: str,
    threshold_range: range = THRESHOLD_RANGE,
    target_size: int = TARGET_SIZE,
    max_pairs: int = None
):
    """
    학습 데이터를 준비하여 파일로 저장합니다.

    Args:
        png_dir: 원본 PNG 폴더
        bmp_dir: 타겟 BMP 폴더
        output_dir: 출력 폴더
        threshold_range: threshold 범위
        target_size: 출력 이미지 크기
        max_pairs: 최대 처리할 쌍 수 (테스트용)
    """
    # 출력 폴더 생성
    input_dir = os.path.join(output_dir, "input")
    condition_dir = os.path.join(output_dir, "condition")
    target_dir = os.path.join(output_dir, "target")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(condition_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    # PNG/BMP 쌍 찾기
    pairs = find_matching_pairs(png_dir, bmp_dir)
    print(f"발견된 PNG/BMP 쌍: {len(pairs)}개")

    if max_pairs:
        pairs = pairs[:max_pairs]
        print(f"처리할 쌍 (제한): {len(pairs)}개")

    total_generated = 0
    threshold_list = list(threshold_range)

    for i, (png_path, bmp_path) in enumerate(pairs):
        # 파일명 추출 (경로 구조 유지)
        rel_path = os.path.relpath(png_path, png_dir)
        base_name = os.path.splitext(rel_path)[0].replace("/", "_").replace("\\", "_")

        # 이미지 로드
        try:
            grayscale = load_image_as_grayscale(png_path)
            target_binary = load_bmp_as_binary(bmp_path)
        except Exception as e:
            print(f"  [오류] {png_path}: {e}")
            continue

        # 타겟 이미지 크기 맞추기 (0-1 -> 0-255)
        target_uint8 = (target_binary * 255).astype(np.uint8)

        # 패딩 적용
        grayscale_padded = center_pad(grayscale, target_size, PAD_VALUE_WHITE)
        target_padded = center_pad(target_uint8, target_size, PAD_VALUE_WHITE)

        # 조건 이미지 저장 (원본 grayscale - 한 번만)
        condition_filename = f"{base_name}_condition.png"
        condition_path = os.path.join(condition_dir, condition_filename)
        cv2.imwrite(condition_path, grayscale_padded)

        # 타겟 이미지 저장 (깨끗한 BMP - 한 번만)
        target_filename = f"{base_name}_target.png"
        target_path = os.path.join(target_dir, target_filename)
        cv2.imwrite(target_path, target_padded)

        # 각 threshold 레벨에 대해 입력 이미지 생성
        for thresh in threshold_list:
            # threshold 적용
            thresholded = apply_threshold(grayscale_padded, thresh)

            # 입력 이미지 저장
            input_filename = f"{base_name}_thresh{thresh:03d}.png"
            input_path = os.path.join(input_dir, input_filename)
            cv2.imwrite(input_path, thresholded)

            total_generated += 1

        if (i + 1) % 10 == 0:
            print(f"  진행: {i+1}/{len(pairs)} 쌍 처리완료 ({total_generated} 파일 생성)")

    # 메타데이터 저장
    metadata = {
        'source_png_dir': png_dir,
        'source_bmp_dir': bmp_dir,
        'num_original_pairs': len(pairs),
        'threshold_range': f"{threshold_list[0]}-{threshold_list[-1]}",
        'num_thresholds': len(threshold_list),
        'total_input_files': total_generated,
        'target_size': target_size,
        'structure': {
            'input': '각 threshold 레벨로 이진화된 PNG (노이즈 입력)',
            'condition': '원본 grayscale PNG (조건 입력)',
            'target': '깨끗한 BMP (목표 출력)'
        }
    }

    metadata_path = os.path.join(output_dir, "metadata.txt")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write("=== 학습 데이터 메타데이터 ===\n\n")
        for key, value in metadata.items():
            if isinstance(value, dict):
                f.write(f"{key}:\n")
                for k, v in value.items():
                    f.write(f"  {k}: {v}\n")
            else:
                f.write(f"{key}: {value}\n")

    print(f"\n=== 완료 ===")
    print(f"원본 쌍: {len(pairs)}개")
    print(f"Threshold 레벨: {len(threshold_list)}개 ({threshold_list[0]} ~ {threshold_list[-1]})")
    print(f"생성된 입력 파일: {total_generated}개")
    print(f"생성된 조건 파일: {len(pairs)}개")
    print(f"생성된 타겟 파일: {len(pairs)}개")
    print(f"데이터 증강 비율: {total_generated / len(pairs):.1f}x")
    print(f"\n출력 폴더: {output_dir}")
    print(f"  - input/: threshold 적용된 이진 이미지 (학습 입력)")
    print(f"  - condition/: 원본 grayscale 이미지 (조건)")
    print(f"  - target/: 깨끗한 BMP 이미지 (학습 목표)")


def visualize_sample(output_dir: str, sample_name: str = None):
    """
    샘플 데이터를 시각화합니다.

    Args:
        output_dir: 학습 데이터 폴더
        sample_name: 특정 샘플 이름 (없으면 첫 번째 샘플)
    """
    import matplotlib.pyplot as plt

    input_dir = os.path.join(output_dir, "input")
    condition_dir = os.path.join(output_dir, "condition")
    target_dir = os.path.join(output_dir, "target")

    # 샘플 찾기
    if sample_name is None:
        condition_files = sorted(os.listdir(condition_dir))
        if not condition_files:
            print("조건 파일이 없습니다.")
            return
        sample_name = condition_files[0].replace("_condition.png", "")

    # 파일 로드
    condition_path = os.path.join(condition_dir, f"{sample_name}_condition.png")
    target_path = os.path.join(target_dir, f"{sample_name}_target.png")

    condition_img = cv2.imread(condition_path, cv2.IMREAD_GRAYSCALE)
    target_img = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)

    # threshold 샘플들
    thresholds_to_show = [115, 120, 125, 130, 135, 140, 145]
    input_imgs = []
    for thresh in thresholds_to_show:
        input_path = os.path.join(input_dir, f"{sample_name}_thresh{thresh:03d}.png")
        if os.path.exists(input_path):
            input_imgs.append((thresh, cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)))

    # 시각화
    n_cols = len(input_imgs) + 2  # condition + inputs + target
    fig, axes = plt.subplots(1, n_cols, figsize=(3*n_cols, 3))

    axes[0].imshow(condition_img, cmap='gray')
    axes[0].set_title('Condition\n(Original)')
    axes[0].axis('off')

    for i, (thresh, img) in enumerate(input_imgs):
        axes[i+1].imshow(img, cmap='gray')
        axes[i+1].set_title(f'Input\nThresh={thresh}')
        axes[i+1].axis('off')

    axes[-1].imshow(target_img, cmap='gray')
    axes[-1].set_title('Target\n(Clean BMP)')
    axes[-1].axis('off')

    plt.suptitle(f'Sample: {sample_name}', fontsize=14)
    plt.tight_layout()

    # 저장
    vis_path = os.path.join(output_dir, f"visualization_{sample_name}.png")
    plt.savefig(vis_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"시각화 저장: {vis_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='학습 데이터 준비')
    parser.add_argument('--png-dir', type=str,
                        default=os.path.join(ORIGINAL_PROJECT, "sample/LG_PNG_125"),
                        help='원본 PNG 폴더')
    parser.add_argument('--bmp-dir', type=str,
                        default=os.path.join(ORIGINAL_PROJECT, "sample/LG_BMP_125"),
                        help='타겟 BMP 폴더')
    parser.add_argument('--output', type=str,
                        default="c:/AI/DEV/Tools/diffusion_font_binarize/training_data",
                        help='출력 폴더')
    parser.add_argument('--max-pairs', type=int, default=None,
                        help='최대 처리할 쌍 수 (테스트용)')
    parser.add_argument('--visualize', action='store_true',
                        help='샘플 시각화 생성')
    parser.add_argument('--threshold-start', type=int, default=115,
                        help='Threshold 시작값')
    parser.add_argument('--threshold-end', type=int, default=145,
                        help='Threshold 종료값')

    args = parser.parse_args()

    threshold_range = range(args.threshold_start, args.threshold_end + 1)

    print("=== 디퓨전 학습 데이터 준비 ===\n")
    print(f"PNG 소스: {args.png_dir}")
    print(f"BMP 소스: {args.bmp_dir}")
    print(f"출력 폴더: {args.output}")
    print(f"Threshold 범위: {args.threshold_start} ~ {args.threshold_end}")
    print(f"이미지 크기: {TARGET_SIZE}x{TARGET_SIZE}")
    print()

    prepare_training_data(
        png_dir=args.png_dir,
        bmp_dir=args.bmp_dir,
        output_dir=args.output,
        threshold_range=threshold_range,
        max_pairs=args.max_pairs
    )

    if args.visualize:
        print("\n샘플 시각화 생성 중...")
        visualize_sample(args.output)
