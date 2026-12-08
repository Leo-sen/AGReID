import argparse
import logging
from pathlib import Path
import random

import numpy as np
import torch
from yacs.config import CfgNode

from backbone import VisualEncoder
from data import build_loaders
from erasure import tracked_erasure
from metrics import eval_func
from model import CommonEvidenceModel, fused_similarity
from objective import calibration_loss, compute_losses

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "agreid.yml"
LOG = logging.getLogger("CommonEvidence")


@torch.no_grad()
def evaluate(cfg, model, protocols, device, *, global_only=False):
    model.eval()
    results = {}
    use_fusion = cfg.EVIDENCE.ENABLED and not global_only
    keys = ("features", "slots", "support") if use_fusion else ("features",)
    for name, (loader, num_query) in protocols.items():
        parts = {key: [] for key in keys}
        pids, cameras = [], []
        for images, ids, cams, _ in loader:
            out = model(images.to(device), global_only=global_only)
            for key in parts:
                parts[key].append(out[key].float().cpu())
            pids.extend(ids.tolist())
            cameras.extend(cams.tolist())
        features = {key: torch.cat(values) for key, values in parts.items()}
        gallery = {key: value[num_query:].to(device) for key, value in features.items()}
        distances = []
        fusion_stats = []
        for start in range(0, num_query, cfg.TEST.DISTANCE_CHUNK):
            stop = min(start + cfg.TEST.DISTANCE_CHUNK, num_query)
            query = {key: value[start:stop].to(device) for key, value in features.items()}
            c = cfg.EVIDENCE
            score = fused_similarity(
                query, gallery, c.MAX_LOCAL_WEIGHT, c.COVERAGE_BETA, c.EPSILON,
                return_details=use_fusion)
            if use_fusion:
                score, alpha = score
                alpha = alpha.double()
                fusion_stats.append(torch.stack((alpha.sum(), alpha.square().sum())))
            distances.append(-score.cpu().numpy())
        pids, cameras = np.asarray(pids), np.asarray(cameras)
        times = np.asarray([record[4] for record in loader.dataset.records])
        cmc, ap, inp, _, _ = eval_func(
            np.concatenate(distances), pids[:num_query], pids[num_query:],
            cameras[:num_query], cameras[num_query:], times[:num_query], times[num_query:],
            time_mode=cfg.TEST.TIME_MODE)
        if fusion_stats:
            sums = torch.stack(fusion_stats).sum(dim=0).cpu()
            pairs = num_query * (len(pids) - num_query)
            mean, mean_square = sums / pairs
            variance = (mean_square - mean.square()).clamp_min(0)
            LOG.info("%s local_weight alpha_mean=%.4f alpha_var=%.6g", name, mean, variance)
        ranks = {f"Rank-{rank}": float(cmc[rank - 1]) for rank in (1, 5, 10) if rank <= len(cmc)}
        results[name] = (float(np.mean(ap)), float(np.mean(inp)), ranks)
        LOG.info("%s mAP=%.4f mINP=%.4f %s", name, *results[name])
    return float(np.mean([result[0] for result in results.values()])), results


def train(cfg, model, loader, protocols, device, output):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.SOLVER.BASE_LR,
                                  weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, list(cfg.SOLVER.STEPS), gamma=cfg.SOLVER.GAMMA)
    amp = cfg.SOLVER.AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    evidence = cfg.EVIDENCE
    separate_calibration = evidence.ENABLED and evidence.SEPARATE_CALIBRATION
    if separate_calibration:
        calibration_rng = random.Random(cfg.SOLVER.SEED + 1)
        calibration_generator = torch.Generator(device=device).manual_seed(cfg.SOLVER.SEED + 1)
    best = -1.0
    best_epoch = None
    best_results = {}
    for epoch in range(1, cfg.SOLVER.MAX_EPOCHS + 1):
        model.train()
        warming_up = evidence.ENABLED and evidence.WARMUP_ENABLED and epoch <= evidence.WARMUP_EPOCHS
        evidence_active = evidence.ENABLED and not warming_up
        support_var_sum = torch.zeros((), device=device)
        support_count = 0
        for step, (clean, ids, _, views) in enumerate(loader, 1):
            clean, ids, views = (batch.to(device, non_blocking=True) for batch in (clean, ids, views))
            images, mask = tracked_erasure(clean, cfg.INPUT.RE_PROB,
                                            model.visual.patch_size, model.visual.stride)
            reference = None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                if evidence_active:
                    # A no-grad pass inside the training autocast cache can
                    # cache detached casts of trainable backbone parameters.
                    with torch.no_grad(), torch.autocast(
                            device.type, enabled=amp, cache_enabled=False):
                        reference = model(clean, reference=True)
                out = model(images, global_only=warming_up)
                losses = compute_losses(
                    cfg, out, ids, views, mask, reference, separate_calibration=separate_calibration)
            scaler.scale(sum(losses.values())).backward()
            if separate_calibration and reference is not None:
                calibration_images, calibration_mask = tracked_erasure(
                    clean, evidence.CALIBRATION_ERASE_PROB,
                    model.visual.patch_size, model.visual.stride,
                    rng=calibration_rng, generator=calibration_generator,
                    min_area=evidence.CALIBRATION_ERASE_MIN_AREA,
                    max_area=evidence.CALIBRATION_ERASE_MAX_AREA)
                with torch.autocast(device.type, enabled=amp):
                    logits = model(calibration_images, support_only=True)
                    loss = evidence.CALIBRATION_WEIGHT * calibration_loss(
                        logits, calibration_mask, reference)
                # Release the main branch graph before building this one.
                scaler.scale(loss).backward()
                losses["calibration"] = loss.detach()
            scaler.step(optimizer)
            scaler.update()
            if evidence_active:
                support = out["support"].detach()
                support_var_sum += support.var(dim=1, unbiased=False).sum()
                support_count += support.shape[0]
            if step == 1 or step % cfg.SOLVER.LOG_PERIOD == 0:
                values = {key: round(value.item(), 5) for key, value in losses.items()}
                support_log = ""
                if evidence_active:
                    support_log = f" mean_support={out['support'].detach().mean().item():.4f}"
                LOG.info("epoch=%d step=%d losses=%s%s", epoch, step, values, support_log)
        if support_count:
            LOG.info("epoch=%d mean_within_image_support_var=%.6g", epoch,
                     (support_var_sum / support_count).item())
        scheduler.step()
        if epoch % cfg.TEST.EVAL_PERIOD == 0 or epoch == cfg.SOLVER.MAX_EPOCHS:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            mean_ap, results = evaluate(cfg, model, protocols, device, global_only=warming_up)
            retrieval = "mixed" if evidence_active else "global"
            LOG.info("epoch=%d mean_mAP=%.4f retrieval=%s", epoch, mean_ap, retrieval)
            if mean_ap > best:
                best = mean_ap
                best_epoch, best_results, best_retrieval = epoch, results, retrieval
                torch.save(model.state_dict(), output / "model_best.pth")
                LOG.info("Saved best checkpoint at epoch %d", epoch)
    if best_epoch is not None:
        LOG.info("Best result epoch=%d mean_mAP=%.4f retrieval=%s", best_epoch, best, best_retrieval)
        for name, result in best_results.items():
            LOG.info("Best epoch=%d %s mAP=%.4f mINP=%.4f %s", best_epoch, name, *result)


def main():
    parser = argparse.ArgumentParser(description="Common-evidence learning for AG-ReID")
    parser.add_argument("--config_file", default=DEFAULT_CONFIG)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    with DEFAULT_CONFIG.open() as config:
        cfg = CfgNode.load_cfg(config)
    cfg.merge_from_file(str(args.config_file))
    cfg.merge_from_list(args.opts)
    if cfg.TEST.NUM_WORKERS < 0:
        parser.error("TEST.NUM_WORKERS must be nonnegative")
    if not 0 < cfg.EVIDENCE.CALIBRATION_ERASE_MIN_AREA <= cfg.EVIDENCE.CALIBRATION_ERASE_MAX_AREA <= 1:
        parser.error("Calibration erase area must satisfy 0 < min <= max <= 1")
    if not 0 < cfg.EVIDENCE.CALIBRATION_ERASE_PROB <= 1:
        parser.error("EVIDENCE.CALIBRATION_ERASE_PROB must be in (0, 1]")
    if cfg.EVIDENCE.WARMUP_EPOCHS < 0:
        parser.error("EVIDENCE.WARMUP_EPOCHS must be nonnegative")
    if (cfg.EVIDENCE.NUM_SLOTS < 2 or cfg.EVIDENCE.DIM < 1 or cfg.EVIDENCE.MINING_CHUNK < 1
            or cfg.TEST.DISTANCE_CHUNK < 1 or cfg.TEST.EVAL_PERIOD < 1 or cfg.SOLVER.LOG_PERIOD < 1
            or min(cfg.EVIDENCE.EPSILON, cfg.EVIDENCE.COVERAGE_BETA) <= 0
            or not 0 <= cfg.INPUT.RE_PROB <= 1 or not 0 <= cfg.EVIDENCE.MAX_LOCAL_WEIGHT <= 1):
        parser.error("Invalid slot, erasure, retrieval or logging configuration")
    for section, key in ((cfg.MODEL, "PRETRAIN_PATH"), (cfg.DATASETS, "ROOT_DIR"),
                         (cfg.TEST, "WEIGHT"), (cfg, "OUTPUT_DIR")):
        if section[key]:
            section[key] = str((ROOT / section[key]).resolve())
    cfg.freeze()

    seed = cfg.SOLVER.SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(cfg.OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    log_name = "eval.log" if args.eval_only else "train.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / log_name)])
    LOG.info("device=%s settings\n%s", device, cfg)
    loader, protocols, num_classes = build_loaders(cfg)
    visual = VisualEncoder.from_clip(cfg.MODEL.PRETRAIN_PATH, cfg.INPUT.SIZE, cfg.MODEL.STRIDE)
    model = CommonEvidenceModel(visual, num_classes, cfg.EVIDENCE.NUM_SLOTS,
                                cfg.EVIDENCE.DIM, cfg.EVIDENCE.ENABLED).to(device)
    if args.eval_only:
        path = Path(cfg.TEST.WEIGHT) if cfg.TEST.WEIGHT else output / "model_best.pth"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "identity_norm.weight" not in state and "identity_norm.bias" not in state:
            model.identity_norm = torch.nn.Identity()
        model.load_state_dict(state)
        mean_ap, _ = evaluate(cfg, model, protocols, device)
        LOG.info("mean_mAP=%.4f", mean_ap)
    else:
        train(cfg, model, loader, protocols, device, output)


if __name__ == "__main__":
    main()
