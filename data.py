"""Image loading and retrieval protocols from Ours, using identity and view only."""

from pathlib import Path
import re

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from sampler import RandomIdentitySampler


def read_split(directory, dataset="AGReID"):
    records = []
    pattern = {"AGReID": "*.jpg", "AGReIDv2": "*/*.jpg", "CARGO": "**/*.jpg"}[dataset]
    for path in sorted(directory.glob(pattern)):
        if dataset == "CARGO":
            camera_name, time, identity, *_ = path.stem.split("_")
            pid = int(identity)
            camera = int(camera_name[3:]) - 1
            view = int(camera < 5)
            time_id = {"day": 1, "night": 0}[time]
        else:
            parts = re.search(r"P([-\d]+)T([-\d]+)A([-\d]+)", path.name).groups()
            pid = int("".join(parts))
            raw_camera = int(re.search(r"C([-\d]+)F([-\d]+)", path.name)[1])
            view = ({3: 0, 2: 1}.get(raw_camera, 2)
                    if dataset == "AGReIDv2" else int(raw_camera != 3))
            camera = view
            time_id = int(parts[2][-1])
        if pid != -1:
            records.append((path, pid, camera, view, time_id, None))
    if not records:
        raise ValueError(f"No {dataset} images found in {directory}")
    return records


def view_protocol(query, gallery, query_view, gallery_view):
    gallery = [row for row in gallery if row[3] == gallery_view]
    gallery_ids = {row[1] for row in gallery}
    query = [row for row in query if row[3] == query_view and row[1] in gallery_ids]
    return query, gallery


def retrieval_splits(root, dataset):
    if dataset == "AGReID":
        return {
            f"AGReID_{name}": (read_split(root / f"query_all_c{q}"),
                              read_split(root / f"bounding_box_test_all_c{g}"))
            for name, q, g in (("AG", 0, 3), ("GA", 3, 0))
        }

    query, gallery = (read_split(root / split, dataset) for split in ("query", "gallery"))
    splits = {dataset: (query, gallery)}
    if dataset == "AGReIDv2":
        for name, q, g in (("AC", 2, 0), ("CA", 0, 2), ("AW", 2, 1), ("WA", 1, 2)):
            splits[f"{dataset}_{name}"] = view_protocol(query, gallery, q, g)
    else:
        # Ours' CARGO_AG protocol treats each view as a virtual camera, so
        # same-view positives are excluded from the retrieval metric.
        splits["CARGO_AG"] = tuple(
            [(path, pid, 1 - view, view, time, extra)
             for path, pid, _, view, time, extra in rows]
            for rows in (query, gallery)
        )
        splits["CARGO_AA"] = view_protocol(query, gallery, 1, 1)
        splits["CARGO_GG"] = view_protocol(query, gallery, 0, 0)
    return splits


class Images(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, pid, camera, view, _, _ = self.records[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), pid, camera, view


def build_loaders(cfg):
    dataset = cfg.DATASETS.NAME
    folders = {
        "AGReID": ("AG-ReID", "bounding_box_train"),
        "AGReIDv2": ("AG-ReID.v2", "train_all"),
        "CARGO": ("CARGO", "train"),
    }
    if dataset not in folders:
        raise ValueError(f"Unsupported dataset: {dataset}")
    folder, training_split = folders[dataset]
    root = Path(cfg.DATASETS.ROOT_DIR) / folder
    records = read_split(root / training_split, dataset)
    # Match Ours: populate the set in sorted image-path order, then enumerate it.
    pids = set()
    for row in records:
        pids.add(row[1])
    identities = {pid: idx for idx, pid in enumerate(pids)}
    records = [(path, identities[pid], *rest) for path, pid, *rest in records]

    size = tuple(cfg.INPUT.SIZE)
    normalize = [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
    train_transform = T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.Pad(cfg.INPUT.PADDING), T.RandomCrop(size),
        *normalize,
    ])
    test_transform = T.Compose([T.Resize(size), *normalize])
    batch_size, instances = cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE
    if instances < 2 or batch_size % instances or not 2 <= batch_size // instances <= len(identities):
        raise ValueError("PK batches require at least two identities and two instances per identity")
    sampler = RandomIdentitySampler(records, batch_size, instances)
    # Locking host pages through CUDA can fail even with ample free VRAM.
    train = DataLoader(Images(records, train_transform), batch_size=batch_size,
                       sampler=sampler, drop_last=True,
                       num_workers=cfg.DATALOADER.NUM_WORKERS, pin_memory=False)

    protocols = {}
    splits = retrieval_splits(root, dataset)
    if not cfg.DATASETS.TESTS or len(set(cfg.DATASETS.TESTS)) != len(cfg.DATASETS.TESTS):
        raise ValueError("DATASETS.TESTS must list at least one protocol without duplicates")
    for name in cfg.DATASETS.TESTS:
        if name not in splits:
            raise ValueError(f"Unknown protocol {name!r} for {dataset}; valid protocols: {list(splits)}")
        query, gallery = splits[name]
        if not query or not gallery:
            raise ValueError(f"Empty query or gallery for {name}")
        loader = DataLoader(Images(query + gallery, test_transform),
                            batch_size=cfg.TEST.IMS_PER_BATCH,
                            num_workers=cfg.TEST.NUM_WORKERS, pin_memory=False)
        protocols[name] = (loader, len(query))
    return train, protocols, len(identities)
