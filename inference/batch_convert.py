#!/usr/bin/env python
"""
Diffusion Font Binarizer - Batch Conversion

여러 PNG 파일을 일괄 처리하여 BMP로 변환.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from inference.binarizer import DiffusionBinarizer


def find_png_files(input_dir: str) -> List[Path]:
    """PNG 파일 목록 수집"""
    input_path = Path(input_dir)
    png_files = list(input_path.glob("*.png"))
    png_files.extend(input_path.glob("*.PNG"))
    return sorted(set(png_files))


def calculate_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """픽셀 정확도 계산"""
    pred_binary = (pred > 127).astype(np.uint8)
    target_binary = (target > 127).astype(np.uint8)

    # 크기 맞추기
    if pred_binary.shape != target_binary.shape:
        h, w = min(pred_binary.shape[0], target_binary.shape[0]), \
               min(pred_binary.shape[1], target_binary.shape[1])
        pred_binary = pred_binary[:h, :w]
        target_binary = target_binary[:h, :w]

    correct = np.sum(pred_binary == target_binary)
    total = pred_binary.size

    return correct / total


def batch_convert(
    binarizer: DiffusionBinarizer,
    png_files: List[Path],
    output_dir: Path,
    target_dir: Path = None,
    save_comparison: bool = False
) -> dict:
    """
    배치 변환 수행.

    Args:
        binarizer: DiffusionBinarizer 인스턴스
        png_files: PNG 파일 목록
        output_dir: 출력 디렉토리
        target_dir: 정답 BMP 디렉토리 (정확도 계산용)
        save_comparison: 비교 이미지 저장 여부

    Returns:
        결과 통계 딕셔너리
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if save_comparison:
        comparison_dir = output_dir / "comparison"
        comparison_dir.mkdir(exist_ok=True)

    results = {
        'total': len(png_files),
        'success': 0,
        'failed': 0,
        'accuracies': [],
        'times': []
    }

    for png_path in tqdm(png_files, desc="Converting"):
        try:
            start_time = time.time()

            # 변환
            binary = binarizer.binarize(str(png_path))

            elapsed = time.time() - start_time
            results['times'].append(elapsed)

            # 저장
            output_path = output_dir / f"{png_path.stem}.bmp"
            binarizer.save_bmp(binary, str(output_path))

            # 정확도 계산 (정답 있는 경우)
            if target_dir:
                target_path = target_dir / f"{png_path.stem}.bmp"
                if target_path.exists():
                    target = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
                    acc = calculate_accuracy(binary, target)
                    results['accuracies'].append(acc)

                    # 비교 이미지 저장
                    if save_comparison:
                        input_img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)

                        # 크기 맞추기
                        h = max(input_img.shape[0], binary.shape[0], target.shape[0])
                        w = max(input_img.shape[1], binary.shape[1], target.shape[1])

                        def pad_to_size(img, h, w):
                            padded = np.ones((h, w), dtype=np.uint8) * 255
                            padded[:img.shape[0], :img.shape[1]] = img
                            return padded

                        input_padded = pad_to_size(input_img, h, w)
                        pred_padded = pad_to_size(binary, h, w)
                        target_padded = pad_to_size(target, h, w)

                        # 차이 시각화
                        diff = np.abs(pred_padded.astype(int) - target_padded.astype(int))
                        diff = (diff > 0).astype(np.uint8) * 255

                        # 결합
                        comparison = np.hstack([
                            input_padded,
                            pred_padded,
                            target_padded,
                            diff
                        ])

                        # 레이블 추가
                        comparison_rgb = cv2.cvtColor(comparison, cv2.COLOR_GRAY2BGR)
                        cv2.putText(comparison_rgb, f"Input", (10, 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        cv2.putText(comparison_rgb, f"Pred", (w + 10, 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        cv2.putText(comparison_rgb, f"Target", (2*w + 10, 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        cv2.putText(comparison_rgb, f"Diff ({acc*100:.2f}%)", (3*w + 10, 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                        cv2.imwrite(
                            str(comparison_dir / f"{png_path.stem}_comparison.png"),
                            comparison_rgb
                        )

            results['success'] += 1

        except Exception as e:
            print(f"\n오류 ({png_path.name}): {e}")
            results['failed'] += 1

    return results


def main():
    parser = argparse.ArgumentParser(description='Batch diffusion font binarization')
    parser.add_argument('--input-dir', '-i', type=str, required=True,
                       help='입력 PNG 디렉토리')
    parser.add_argument('--output-dir', '-o', type=str, default='output/converted',
                       help='출력 BMP 디렉토리')
    parser.add_argument('--target-dir', '-t', type=str, default=None,
                       help='정답 BMP 디렉토리 (정확도 계산용)')
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                       help='체크포인트 경로')
    parser.add_argument('--steps', type=int, default=20,
                       help='DDIM 스텝 수')
    parser.add_argument('--threshold', type=int, default=130,
                       help='입력 이진화 threshold')
    parser.add_argument('--compare', action='store_true',
                       help='비교 이미지 저장')
    parser.add_argument('--seed', type=int, default=42,
                       help='랜덤 시드')

    args = parser.parse_args()

    # 파일 목록
    png_files = find_png_files(args.input_dir)
    print(f"PNG 파일: {len(png_files)}개")

    if len(png_files) == 0:
        print("변환할 PNG 파일이 없습니다.")
        return

    # Binarizer 초기화
    binarizer = DiffusionBinarizer(
        checkpoint_path=args.checkpoint,
        num_inference_steps=args.steps,
        threshold=args.threshold,
        seed=args.seed
    )

    # 배치 변환
    output_dir = Path(args.output_dir)
    target_dir = Path(args.target_dir) if args.target_dir else None

    results = batch_convert(
        binarizer,
        png_files,
        output_dir,
        target_dir,
        save_comparison=args.compare
    )

    # 결과 출력
    print("\n" + "=" * 60)
    print("변환 완료!")
    print("=" * 60)
    print(f"  총 파일: {results['total']}")
    print(f"  성공: {results['success']}")
    print(f"  실패: {results['failed']}")

    if results['times']:
        avg_time = np.mean(results['times'])
        print(f"  평균 처리 시간: {avg_time*1000:.1f}ms")

    if results['accuracies']:
        avg_acc = np.mean(results['accuracies'])
        min_acc = np.min(results['accuracies'])
        max_acc = np.max(results['accuracies'])
        print(f"\n정확도:")
        print(f"  평균: {avg_acc*100:.2f}%")
        print(f"  최소: {min_acc*100:.2f}%")
        print(f"  최대: {max_acc*100:.2f}%")

    print(f"\n출력 디렉토리: {output_dir}")


if __name__ == "__main__":
    main()
