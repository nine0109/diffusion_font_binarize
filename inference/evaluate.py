#!/usr/bin/env python
"""
Diffusion Font Binarizer - Evaluation Script

학습된 모델의 정확도를 기존 U-Net (97.57%)과 비교 평가.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import json

import numpy as np
import cv2
from tqdm import tqdm
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from inference.binarizer import DiffusionBinarizer


class FontBinarizationEvaluator:
    """폰트 이진화 평가 클래스"""

    def __init__(
        self,
        checkpoint_path: str,
        num_inference_steps: int = 20,
        threshold: int = 130
    ):
        self.binarizer = DiffusionBinarizer(
            checkpoint_path=checkpoint_path,
            num_inference_steps=num_inference_steps,
            threshold=threshold
        )

    def calculate_metrics(
        self,
        pred: np.ndarray,
        target: np.ndarray
    ) -> Dict[str, float]:
        """
        다양한 메트릭 계산.

        Returns:
            메트릭 딕셔너리:
            - accuracy: 픽셀 정확도
            - dice: Dice coefficient
            - iou: Intersection over Union
            - precision: 정밀도 (검은 픽셀)
            - recall: 재현율 (검은 픽셀)
            - f1: F1 스코어
        """
        # 이진화
        pred_bin = (pred > 127).astype(np.uint8)
        target_bin = (target > 127).astype(np.uint8)

        # 크기 맞추기
        if pred_bin.shape != target_bin.shape:
            h = min(pred_bin.shape[0], target_bin.shape[0])
            w = min(pred_bin.shape[1], target_bin.shape[1])
            pred_bin = pred_bin[:h, :w]
            target_bin = target_bin[:h, :w]

        # 기본 통계
        pred_flat = pred_bin.flatten()
        target_flat = target_bin.flatten()

        # True Positives (둘 다 검은색, 0)
        tp = np.sum((pred_flat == 0) & (target_flat == 0))
        # True Negatives (둘 다 흰색, 1)
        tn = np.sum((pred_flat == 1) & (target_flat == 1))
        # False Positives (예측은 검정, 정답은 흰색)
        fp = np.sum((pred_flat == 0) & (target_flat == 1))
        # False Negatives (예측은 흰색, 정답은 검정)
        fn = np.sum((pred_flat == 1) & (target_flat == 0))

        total = len(pred_flat)

        # Accuracy
        accuracy = (tp + tn) / total

        # Dice coefficient
        dice = (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)

        # IoU
        iou = (tp + 1e-8) / (tp + fp + fn + 1e-8)

        # Precision (검은 픽셀 기준)
        precision = (tp + 1e-8) / (tp + fp + 1e-8)

        # Recall (검은 픽셀 기준)
        recall = (tp + 1e-8) / (tp + fn + 1e-8)

        # F1
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        return {
            'accuracy': accuracy,
            'dice': dice,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }

    def evaluate(
        self,
        png_dir: str,
        bmp_dir: str,
        output_path: str = None
    ) -> Dict:
        """
        전체 데이터셋 평가.

        Args:
            png_dir: 입력 PNG 디렉토리
            bmp_dir: 정답 BMP 디렉토리
            output_path: 결과 JSON 저장 경로

        Returns:
            평가 결과 딕셔너리
        """
        png_path = Path(png_dir)
        bmp_path = Path(bmp_dir)

        # 파일 쌍 찾기
        png_files = list(png_path.glob("*.png"))
        pairs = []

        for png_file in png_files:
            bmp_file = bmp_path / f"{png_file.stem}.bmp"
            if bmp_file.exists():
                pairs.append((png_file, bmp_file))

        print(f"평가 파일 쌍: {len(pairs)}개")

        if len(pairs) == 0:
            print("평가할 파일이 없습니다.")
            return {}

        # 평가
        all_metrics = []
        per_file_results = []

        for png_file, bmp_file in tqdm(pairs, desc="Evaluating"):
            try:
                # 추론
                pred = self.binarizer.binarize(str(png_file))

                # 정답 로드
                target = cv2.imread(str(bmp_file), cv2.IMREAD_GRAYSCALE)

                # 메트릭 계산
                metrics = self.calculate_metrics(pred, target)
                all_metrics.append(metrics)

                per_file_results.append({
                    'file': png_file.name,
                    **metrics
                })

            except Exception as e:
                print(f"\n오류 ({png_file.name}): {e}")

        # 통계 계산
        summary = {}
        for key in ['accuracy', 'dice', 'iou', 'precision', 'recall', 'f1']:
            values = [m[key] for m in all_metrics]
            summary[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }

        # 전체 TP, TN, FP, FN
        total_tp = sum(m['tp'] for m in all_metrics)
        total_tn = sum(m['tn'] for m in all_metrics)
        total_fp = sum(m['fp'] for m in all_metrics)
        total_fn = sum(m['fn'] for m in all_metrics)

        summary['global'] = {
            'accuracy': (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn),
            'dice': (2 * total_tp) / (2 * total_tp + total_fp + total_fn),
            'iou': total_tp / (total_tp + total_fp + total_fn)
        }

        results = {
            'summary': summary,
            'per_file': per_file_results,
            'config': {
                'num_files': len(pairs),
                'inference_steps': self.binarizer.num_inference_steps,
                'threshold': self.binarizer.threshold
            }
        }

        # 결과 출력
        print("\n" + "=" * 60)
        print("평가 결과")
        print("=" * 60)
        print(f"\n파일 수: {len(pairs)}")
        print(f"\n[평균 메트릭]")
        for key in ['accuracy', 'dice', 'iou', 'f1']:
            val = summary[key]
            print(f"  {key:12s}: {val['mean']*100:.2f}% ± {val['std']*100:.2f}%")
            print(f"              (min: {val['min']*100:.2f}%, max: {val['max']*100:.2f}%)")

        print(f"\n[전역 메트릭 (모든 픽셀 통합)]")
        for key, val in summary['global'].items():
            print(f"  {key:12s}: {val*100:.2f}%")

        print(f"\n[기존 U-Net 대비]")
        baseline = 0.9757  # 97.57%
        diff = summary['global']['accuracy'] - baseline
        print(f"  기존 U-Net:    {baseline*100:.2f}%")
        print(f"  Diffusion:     {summary['global']['accuracy']*100:.2f}%")
        print(f"  차이:          {diff*100:+.2f}%")

        # 저장
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n결과 저장: {output_path}")

        return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate diffusion font binarization')
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                       help='체크포인트 경로')
    parser.add_argument('--png-dir', type=str, required=True,
                       help='입력 PNG 디렉토리')
    parser.add_argument('--bmp-dir', type=str, required=True,
                       help='정답 BMP 디렉토리')
    parser.add_argument('--output', '-o', type=str, default='evaluation_results.json',
                       help='결과 JSON 저장 경로')
    parser.add_argument('--steps', type=int, default=20,
                       help='DDIM 스텝 수')
    parser.add_argument('--threshold', type=int, default=130,
                       help='입력 이진화 threshold')

    args = parser.parse_args()

    evaluator = FontBinarizationEvaluator(
        checkpoint_path=args.checkpoint,
        num_inference_steps=args.steps,
        threshold=args.threshold
    )

    evaluator.evaluate(
        png_dir=args.png_dir,
        bmp_dir=args.bmp_dir,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
