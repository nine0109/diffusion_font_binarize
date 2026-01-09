"""
손실 함수 모듈 for Diffusion Font Binarization.

기존 bmp_font_optimize 프로젝트의 손실함수를 참조하여 디퓨전 학습에 맞게 수정.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss for binary segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class BoundaryLoss(nn.Module):
    """
    경계(엣지) 영역에 가중치를 주는 손실 함수.

    경계 부분에서의 오차를 더 크게 페널티.
    """

    def __init__(self, boundary_weight: float = 3.0):
        super().__init__()
        self.boundary_weight = boundary_weight

        # Sobel 필터로 엣지 검출
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 엣지 검출 (target 기준)
        if target.dim() == 4 and target.shape[1] > 1:
            # RGB인 경우 첫 채널만 사용 (grayscale 복제라 동일)
            target_gray = target[:, 0:1, :, :]
        else:
            target_gray = target

        edge_x = F.conv2d(target_gray, self.sobel_x.to(target.device), padding=1)
        edge_y = F.conv2d(target_gray, self.sobel_y.to(target.device), padding=1)
        edge_magnitude = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)

        # 엣지 정규화 (0-1)
        edge_normalized = edge_magnitude / (edge_magnitude.max() + 1e-8)

        # 가중치 맵: 엣지 부분은 boundary_weight, 나머지는 1
        weight_map = 1.0 + (self.boundary_weight - 1.0) * edge_normalized

        # 채널 맞추기
        if pred.shape[1] > 1:
            weight_map = weight_map.repeat(1, pred.shape[1], 1, 1)

        # 가중 BCE 손실
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        weighted_bce = (bce * weight_map).mean()

        return weighted_bce


class OrthogonalLoss(nn.Module):
    """
    직교성 손실: 대각선 패턴 페널티.

    비트맵 폰트는 수평/수직 선이 중요하므로
    대각선 패턴이 생기면 페널티.
    """

    def __init__(self):
        super().__init__()

        # 대각선 검출 커널
        diag1 = torch.tensor([[1, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=torch.float32)
        diag2 = torch.tensor([[0, 0, 1], [0, -2, 0], [1, 0, 0]], dtype=torch.float32)

        self.register_buffer('diag1', diag1.view(1, 1, 3, 3))
        self.register_buffer('diag2', diag2.view(1, 1, 3, 3))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 첫 채널만 사용
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = pred[:, 0:1, :, :]
            target = target[:, 0:1, :, :]

        # 대각선 응답
        pred_d1 = F.conv2d(pred, self.diag1.to(pred.device), padding=1).abs()
        pred_d2 = F.conv2d(pred, self.diag2.to(pred.device), padding=1).abs()

        target_d1 = F.conv2d(target, self.diag1.to(target.device), padding=1).abs()
        target_d2 = F.conv2d(target, self.diag2.to(target.device), padding=1).abs()

        # 타겟보다 더 많은 대각선 패턴이 있으면 페널티
        excess_diag = F.relu(pred_d1 - target_d1) + F.relu(pred_d2 - target_d2)

        return excess_diag.mean()


class DiffusionBinarizationLoss(nn.Module):
    """
    디퓨전 이진화 통합 손실 함수.

    결합:
    1. MSE Loss: 노이즈 예측 (표준 디퓨전)
    2. BCE Loss: 디코딩된 이미지의 이진 분류
    3. Boundary Loss: 엣지 선명도
    4. Dice Loss: 영역 일치도
    5. Orthogonal Loss: 직교성 (선택적)
    """

    def __init__(
        self,
        diffusion_weight: float = 1.0,
        reconstruction_weight: float = 0.5,
        boundary_weight: float = 0.2,
        dice_weight: float = 0.1,
        orthogonal_weight: float = 0.0  # 기본 비활성화
    ):
        super().__init__()

        self.diffusion_weight = diffusion_weight
        self.reconstruction_weight = reconstruction_weight
        self.boundary_weight = boundary_weight
        self.dice_weight = dice_weight
        self.orthogonal_weight = orthogonal_weight

        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.boundary = BoundaryLoss()
        self.orthogonal = OrthogonalLoss()

    def forward(
        self,
        pred_noise: torch.Tensor,
        target_noise: torch.Tensor,
        decoded_pred: torch.Tensor = None,
        decoded_target: torch.Tensor = None
    ) -> dict:
        """
        Args:
            pred_noise: 예측된 노이즈 (latent space)
            target_noise: 실제 노이즈 (latent space)
            decoded_pred: 디코딩된 예측 이미지 (pixel space, optional)
            decoded_target: 디코딩된 타겟 이미지 (pixel space, optional)

        Returns:
            손실값 딕셔너리
        """
        losses = {}

        # 1. 디퓨전 손실 (노이즈 예측)
        diffusion_loss = self.mse(pred_noise, target_noise)
        losses['diffusion'] = diffusion_loss

        total_loss = self.diffusion_weight * diffusion_loss

        # 픽셀 공간 손실 (디코딩된 이미지가 있는 경우)
        if decoded_pred is not None and decoded_target is not None:
            # 2. 재구성 손실 (BCE)
            recon_loss = self.bce(decoded_pred, decoded_target)
            losses['reconstruction'] = recon_loss
            total_loss = total_loss + self.reconstruction_weight * recon_loss

            # 3. 경계 손실
            if self.boundary_weight > 0:
                boundary_loss = self.boundary(decoded_pred, decoded_target)
                losses['boundary'] = boundary_loss
                total_loss = total_loss + self.boundary_weight * boundary_loss

            # 4. Dice 손실
            if self.dice_weight > 0:
                dice_loss = self.dice(decoded_pred, decoded_target)
                losses['dice'] = dice_loss
                total_loss = total_loss + self.dice_weight * dice_loss

            # 5. 직교성 손실
            if self.orthogonal_weight > 0:
                ortho_loss = self.orthogonal(decoded_pred, decoded_target)
                losses['orthogonal'] = ortho_loss
                total_loss = total_loss + self.orthogonal_weight * ortho_loss

        losses['total'] = total_loss

        return losses


if __name__ == "__main__":
    # 테스트
    print("=== 손실 함수 테스트 ===\n")

    batch_size = 2
    channels = 3
    size = 64  # latent size

    # 더미 데이터
    pred_noise = torch.randn(batch_size, 4, size, size)
    target_noise = torch.randn(batch_size, 4, size, size)
    decoded_pred = torch.sigmoid(torch.randn(batch_size, channels, size * 8, size * 8))
    decoded_target = (torch.rand(batch_size, channels, size * 8, size * 8) > 0.5).float()

    # 손실 계산
    criterion = DiffusionBinarizationLoss(
        diffusion_weight=1.0,
        reconstruction_weight=0.5,
        boundary_weight=0.2,
        dice_weight=0.1,
        orthogonal_weight=0.1
    )

    losses = criterion(pred_noise, target_noise, decoded_pred, decoded_target)

    print("손실값:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
