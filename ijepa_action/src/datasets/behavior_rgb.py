# BEHAVIOR-1K view dataset (WM-RepresentationLearning/dataset), RGB views only.
#
# Layout: <root>/<scene>/<room>/<stem>.rgb.png, one row per image in <root>/<scene>/index.jsonl.
# The clean set skips the rooms and anchors listed in <root>/quality_flags.json (see the dataset README).

import json
import os

import numpy as np

from logging import getLogger

import torch
from PIL import Image

_GLOBAL_SEED = 0
logger = getLogger()


def make_behavior_rgb(
    transform,
    batch_size,
    collator=None,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    root_path=None,
    clean_only=True,
    max_images=None,
    exclude_rooms=None,
    drop_last=True,
    seed=0  # meta.seed: the order of the examples in each epoch (0 = as before)
):
    dataset = BehaviorRGB(
        root=root_path,
        transform=transform,
        clean_only=clean_only,
        max_images=max_images,
        exclude_rooms=exclude_rooms)
    logger.info('BEHAVIOR rgb dataset created')
    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        seed=seed)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        # -- spawned workers are slow to start on Windows, so keep them across epochs
        persistent_workers=num_workers > 0)
    logger.info('BEHAVIOR rgb data loader created')

    return dataset, data_loader, dist_sampler


class BehaviorRGB(torch.utils.data.Dataset):

    def __init__(
        self,
        root,
        transform=None,
        clean_only=True,
        max_images=None,
        exclude_rooms=None
    ):
        """
        BehaviorRGB

        All start and move views of every anchor, as plain unlabelled images.

        :param root: dataset directory (holds quality_flags.json and one folder per scene)
        :param transform: transform applied to each PIL image
        :param clean_only: skip the rooms and anchors listed in quality_flags.json
        :param max_images: keep a fixed random subset of this many images (trial runs)
        :param exclude_rooms: JSON file with a list of "scene/room" to skip (the probe's test rooms,
            probes/test_rooms.json)
        """
        self.root = root
        self.transform = transform

        flags = {'rooms': {}, 'anchors': {}}
        if clean_only:
            with open(os.path.join(root, 'quality_flags.json'), 'r') as f:
                flags = json.load(f)
        skip = set()
        if exclude_rooms is not None:
            with open(exclude_rooms, 'r') as f:
                skip = set(json.load(f))

        self.samples = []
        num_excluded, num_skipped = 0, 0
        for scene in sorted(os.listdir(root)):
            index_file = os.path.join(root, scene, 'index.jsonl')
            if not os.path.isfile(index_file):
                continue
            with open(index_file, 'r') as f:
                for line in f:
                    row = json.loads(line)
                    room = f'{scene}/{row["room"]}'
                    if (room in flags['rooms']) or (f'{room}/{row["anchor"]}' in flags['anchors']):
                        num_excluded += 1
                        continue
                    if room in skip:
                        num_skipped += 1
                        continue
                    self.samples.append(os.path.join(root, scene, row['room'], f'{row["stem"]}.rgb.png'))
        logger.info(f'{len(self.samples)} rgb images ({num_excluded} excluded by quality flags, '
                    f'{num_skipped} in the {len(skip)} excluded rooms)')

        if (max_images is not None) and (max_images < len(self.samples)):
            keep = np.random.RandomState(_GLOBAL_SEED).choice(len(self.samples), max_images, replace=False)
            self.samples = [self.samples[i] for i in sorted(keep)]
            logger.info(f'using a fixed random subset of {max_images} images')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img = Image.open(self.samples[index]).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, index
