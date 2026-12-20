#!/usr/bin/env python3
import sys
import logging
from collections import defaultdict
from logging import Logger
from pathlib import Path
import argparse

import lightning as L
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch import nn, optim
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from tqdm import tqdm

from data import CUBDataset
from modeling.backbone import DINOv2Backbone, DINOv2BackboneExpanded, DINOBackboneExpanded
from modeling.pnp import PCA, PNP, PNPCriterion
from modeling.utils import print_parameters
import math
import torch.nn.functional as F
import torch.fft

def train(model: nn.Module, criterion: nn.Module | None, dataloader: DataLoader, epoch: int,
          optimizer: optim.Optimizer | None, logger: Logger, device: torch.device,
          consistency_loss_weight: float = 0.0):

    model.train()
    running_losses = defaultdict(float)
    mca_train = MulticlassAccuracy(num_classes=len(dataloader.dataset.classes), average="micro").to(device)

    for i, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
        batch = tuple(item.to(device) for item in batch)
        images, labels = batch[:2]

        outputs = model(images, labels=labels, current_epoch=epoch)
        loss_dict = criterion(outputs, batch) if criterion is not None else dict()

        loss = sum(val for key, val in loss_dict.items() if not key.startswith("_")) if loss_dict else 0.0


        if consistency_loss_weight > 0:


            images_aug = torch.flip(images, dims=[3])
            outputs_aug = model(images_aug, labels=labels, current_epoch=epoch)

            map_main = outputs['patch_prototype_logits']
            map_aug = outputs_aug['patch_prototype_logits']

            B, N, C_dim, K = map_main.shape
            H = W = int(math.sqrt(N))

            map_main_2d = map_main.reshape(B, H, W, -1).permute(0, 3, 1, 2)
            map_aug_2d = map_aug.reshape(B, H, W, -1).permute(0, 3, 1, 2)

            feat_main = map_main_2d.reshape(-1, H, W)
            feat_aug = torch.flip(map_aug_2d, dims=[3]).reshape(-1, H, W)


            fft_main = torch.fft.fftshift(torch.fft.fft2(feat_main), dim=(-2, -1))
            fft_aug = torch.fft.fftshift(torch.fft.fft2(feat_aug), dim=(-2, -1))


            pad_H, pad_W = H // 2, W // 2
            fft_main_padded = F.pad(fft_main, (pad_W, pad_W, pad_H, pad_H), mode='constant', value=0)
            fft_aug_padded = F.pad(fft_aug, (pad_W, pad_W, pad_H, pad_H), mode='constant', value=0)

            feat_main_smooth = torch.fft.ifft2(torch.fft.ifftshift(fft_main_padded, dim=(-2, -1))).real
            feat_aug_smooth = torch.fft.ifft2(torch.fft.ifftshift(fft_aug_padded, dim=(-2, -1))).real


            amp_main_smooth = torch.abs(torch.fft.fft2(feat_main_smooth))
            amp_aug_smooth = torch.abs(torch.fft.fft2(feat_aug_smooth))

            loss_freq = F.mse_loss(amp_main_smooth, amp_aug_smooth) * 4.0

            final_weight = consistency_loss_weight
            loss_con = loss_freq

            loss = loss + final_weight * loss_con

            loss_dict["l_con"] = final_weight * loss_con
            loss_dict["_l_mse_smooth"] = loss_freq


        if criterion is not None and optimizer is not None:
            if not isinstance(loss, torch.Tensor):
                raise ValueError
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            for k, v in loss_dict.items():
                running_losses[k] += v.item() * dataloader.batch_size

        mca_train(outputs["class_logits"], labels)

    for k, v in running_losses.items():
        loss_avg = v / len(dataloader.dataset)
        logger.info(f"EPOCH {epoch} train {k}: {loss_avg:.4f}")

    epoch_acc_train = mca_train.compute().item()
    logger.info(f"EPOCH {epoch} train acc: {epoch_acc_train:.4f}")


@torch.inference_mode()
def test(model: nn.Module, dataloader: DataLoader, epoch: int,
         logger: Logger, device: torch.device):
    model.eval()
    mca_test = MulticlassAccuracy(num_classes=len(dataloader.dataset.classes), average="micro").to(device)

    for i, batch in enumerate(tqdm(dataloader)):
        batch = tuple(item.to(device) for item in batch)
        images, labels = batch[:2]

        outputs = model(images)

        mca_test(outputs["class_logits"], labels)

    epoch_acc_test = mca_test.compute().item()
    logger.info(f"EPOCH {epoch} test acc: {epoch_acc_test:.4f}")

    return epoch_acc_test


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = argparse.ArgumentParser()

    parser.add_argument("--log-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--data-root", type=str, default="./datasets")
    parser.add_argument("--dataset", type=str, default="CUB", choices=["CUB"])

    parser.add_argument("--backbone", type=str, default="dinov2_vitb14",
                        choices=["dinov2_vitb14", "dinov2_vits14", "dino_vitb16"])
    parser.add_argument("--num-splits", type=int, default=1)

    # Model related hyperparameters
    parser.add_argument("--num-prototypes", type=int, default=5, help="Number of prototypes per class")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--sa-initial-value", type=float, default=0.2)

    # Optimization hyperparameters
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume training from")
    parser.add_argument("--start-epoch", type=int, default=0, help="Manual start epoch number (useful on resumes)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--backbone-lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0)
    parser.add_argument("--classifier-lr", type=float, default=1.0e-6)
    parser.add_argument("--fine-tuning-start-epoch", type=int, default=3)


    parser.add_argument("--confidence-threshold", type=float, default=0.9,
                        help="Confidence threshold for Stage 1 patch filtering (higher = stricter)")
    parser.add_argument("--consistency-loss-weight", type=float, default=150.0,
                        help="Weight for Stage 2 consistency loss (0 to disable)")
    parser.add_argument("--cvac-warmup-epochs", type=int, default=1,
                        help="Number of Stage 1 epochs to disable filtering (Warm-up).")
    parser.add_argument("--truncation-ratio", type=float, default=0.15,
                        help="Top ratio of activations to keep. 1.0 means disabled (keep 100%%).")
    parser.add_argument("--min-keep", type=int, default=3,
                        help="Minimum number of patches to keep to prevent starvation. 0 means disabled.")
    parser.add_argument("--topo-gravity", type=float, default=0.2,
                        help="Weight of the topological distance penalty. 0.0 means disabled (pure Sinkhorn).")

    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler((log_dir / "train.log").as_posix()),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )

    logger = logging.getLogger(__name__)

    L.seed_everything(args.seed)

    normalize = T.Normalize(mean=(0.485, 0.456, 0.406,), std=(0.229, 0.224, 0.225,))
    transforms = T.Compose([
        T.Resize((224, 224,)),
        T.ToTensor(),
        normalize
    ])

    if args.dataset == "CUB":
        logger.info("Train on CUB-200-2011")
        n_classes = 200
        dataset_dir = Path(args.data_root) / "cub200_cropped"
        dataset_train = CUBDataset((dataset_dir / "train_cropped_augmented").as_posix(),
                                   transforms=transforms)
        dataloader_train = DataLoader(dataset=dataset_train, batch_size=128, num_workers=8, shuffle=True)

        dataset_test = CUBDataset((dataset_dir / "test_cropped").as_posix(),
                                  transforms=transforms)
        dataloader_test = DataLoader(dataset=dataset_test, batch_size=128, num_workers=8, shuffle=True)
    else:
        raise NotImplementedError(f"Dataset {args.dataset} is not implemented")

    if "dinov2" in args.backbone:
        if args.num_splits and args.num_splits > 0:
            backbone = DINOv2BackboneExpanded(
                name=args.backbone,
                n_splits=args.num_splits,
                mode="block_expansion",
                freeze_norm_layer=True
            )
        else:
            backbone = DINOv2Backbone(name=args.backbone)
        dim = backbone.dim
    elif "dino" in args.backbone:
        backbone = DINOBackboneExpanded(
            name=args.backbone,
            n_splits=args.num_splits,
            mode="block_expansion",
            freeze_norm_layer=True
        )
        dim = backbone.dim
    else:
        raise NotImplementedError(f"Backbone {args.backbone} not implemented.")

    # Can be substituted with other off-the-shelf methods
    fg_extractor = PCA(bg_class=n_classes, compare_fn="le", threshold=0.5)

    net = PNP(
        backbone=backbone,
        dim=dim,
        fg_extractor=fg_extractor,
        n_prototypes=args.num_prototypes,
        n_classes=n_classes,
        gamma=args.gamma,
        temperature=args.temperature,
        sa_init=args.sa_initial_value,
        use_sinkhorn=True,
        norm_prototypes=False,
        confidence_threshold=args.confidence_threshold,
        warmup_epochs=args.cvac_warmup_epochs,
        fine_tuning_start_epoch=args.fine_tuning_start_epoch,
        truncation_ratio=args.truncation_ratio,
        min_keep=args.min_keep,
        topo_gravity=args.topo_gravity
    )
    criterion = PNPCriterion(l_ppd_coef=0.8, n_prototypes=args.num_prototypes, num_classes=n_classes)

    net.to(device)

    best_epoch, best_test_epoch = 0, 0.0

    if args.resume:
        if Path(args.resume).is_file():
            logger.info(f"Resuming from checkpoint: {args.resume}")
            ckpt = torch.load(args.resume, map_location="cpu")
            net.load_state_dict(ckpt["state_dict"])
        else:
            logger.warning(f"Checkpoint not found at {args.resume}, starting from scratch.")

    for epoch in range(args.start_epoch, args.epochs):
        is_fine_tuning = epoch >= args.fine_tuning_start_epoch

        # Stage 2 training
        if is_fine_tuning:
            logger.info("Start fine-tuning backbone...")
            for name, param in net.named_parameters():
                param.requires_grad = ("backbone" not in name) and ("fg_extractor" not in name)

            net.backbone.set_requires_grad()

            param_groups = [{'params': net.backbone.learnable_parameters(),
                             'lr': args.backbone_lr}]
            param_groups += [{'params': net.classifier.parameters(), 'lr': args.classifier_lr}]

            optimizer = optim.Adam(param_groups)

            net.optimizing_prototypes = False
        # Stage 1 training
        else:
            for params in net.parameters():
                params.requires_grad = False
            optimizer = None
            net.optimizing_prototypes = True

        if epoch > 0:
            net.initializing = False

        print_parameters(net=net, logger=logger)
        logger.info(f"net.initializing: {net.initializing}")
        logger.info(f"net.optimizing_prototypes: {net.optimizing_prototypes}")

        train(
            model=net,
            criterion=criterion if is_fine_tuning else None,
            dataloader=dataloader_train,
            epoch=epoch,
            optimizer=optimizer if is_fine_tuning else None,
            logger=logger,
            device=device,
            consistency_loss_weight=args.consistency_loss_weight if is_fine_tuning else 0.0
        )

        epoch_acc_test = test(model=net, dataloader=dataloader_test, epoch=epoch, logger=logger, device=device)

        torch.save(
            dict(
                state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                hparams=vars(args),
            ),
            log_dir / "ckpt.pth"
        )
        logger.info("Model saved as ckpt.pth")

        if epoch_acc_test > best_test_epoch:
            best_val_acc = epoch_acc_test
            best_epoch = epoch

    logger.info(f"DONE! Best epoch is epoch {best_epoch} with accuracy {best_val_acc}.")


if __name__ == '__main__':
    main()
