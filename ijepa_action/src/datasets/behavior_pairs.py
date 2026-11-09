# BEHAVIOR-1K view dataset (WM-RepresentationLearning/dataset), training examples for action-conditioned prediction:
# (image before, image after, the camera motion between them).
#
# The examples are not chosen here. They come from a file that ../make_run_pairs.py writes from a run file and a seed
# (runs/pairs/<run>_seed<S>_mag<M>.npz). Every example in the file is used once per epoch, in a new random order each
# epoch, the way the single-image run goes over its images.
# The file stores the motion in degrees and metres: d_yaw_deg, d_pitch_deg, d_forward_m, d_lateral_m, d_height_m (see
# make_run_pairs.py). Each number is divided by the run's cap for it before it reaches the predictor, so all five
# span -1 to 1: turn by caps.turn_deg, look by caps.look_deg, forward and lateral by caps.distance_m, and height by the
# smaller of caps.distance_m and 0.4 m (the largest height difference between anchors). The caps are read from the file;
# a run file can instead give the five divisors as action_scale.
# Both images of an example get the same random crop, so the motion still describes how the two views differ.

import json
import os

import numpy as np

from logging import getLogger

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image

ACTION_KEYS = ('d_yaw_deg', 'd_pitch_deg', 'd_forward_m', 'd_lateral_m', 'd_height_m')
MAX_HEIGHT_M = 0.4  # cameras sit 1.10-1.50 m high
logger = getLogger()


def make_behavior_pairs(
    transform,
    batch_size,
    collator=None,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    root_path=None,
    pairs_file=None,
    exclude_rooms=None,
    drop_last=True,
    seed=0  # meta.seed: the order of the examples in each epoch (0 = as before)
):
    dataset = BehaviorPairs(
        root=root_path,
        pairs_file=pairs_file,
        transform=transform,
        exclude_rooms=exclude_rooms)
    logger.info('BEHAVIOR pairs dataset created')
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
    logger.info('BEHAVIOR pairs data loader created')

    return dataset, data_loader, dist_sampler


class PairTransform(object):
    """The same RandomResizedCrop on both images of a pair, then to tensor and normalize."""

    def __init__(
        self,
        crop_size=224,
        crop_scale=(0.3, 1.0),
        normalization=((0.485, 0.456, 0.406),
                       (0.229, 0.224, 0.225))
    ):
        self.crop = transforms.RandomResizedCrop(crop_size, scale=crop_scale)
        self.post = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1])])

    def __call__(self, before, after):
        i, j, h, w = self.crop.get_params(before, self.crop.scale, self.crop.ratio)
        out = []
        for img in (before, after):
            img = TF.resized_crop(img, i, j, h, w, self.crop.size, self.crop.interpolation, antialias=self.crop.antialias)
            out.append(self.post(img))
        return out[0], out[1]


class BehaviorPairs(torch.utils.data.Dataset):

    def __init__(
        self,
        root,
        pairs_file,
        transform=None,
        exclude_rooms=None
    ):
        """
        BehaviorPairs

        The examples listed in a make_run_pairs.py file.

        :param root: dataset directory (the images)
        :param pairs_file: .npz written by make_run_pairs.py
        :param transform: PairTransform, applied to (before, after)
        :param exclude_rooms: JSON file with a list of "scene/room" (the probe's test rooms, probes/test_rooms.json);
            the run stops if the pairs file uses an image from one of them
        """
        self.transform = transform
        with np.load(pairs_file) as z:
            keys = tuple(str(k) for k in z['action_keys'])
            assert keys == ACTION_KEYS, f'{pairs_file}: motion {keys}, expected {ACTION_KEYS}'
            images, self.before, self.after = z['images'], z['before'], z['after']
            settings = json.loads(str(z['settings']))
            caps = settings['caps']
            if 'action_scale' in settings:  # set explicitly in the run file (runs whose caps are not turn / look caps)
                self.scale = np.array(settings['action_scale'], np.float32)
            else:
                self.scale = np.array([caps['turn_deg'], caps['look_deg'], caps['distance_m'], caps['distance_m'],
                                       min(caps['distance_m'], MAX_HEIGHT_M)], np.float32)
            self.actions = (z['action'] / self.scale).astype(np.float32)
        used = np.unique(np.concatenate([self.before, self.after]))
        if exclude_rooms is not None:
            with open(exclude_rooms, 'r') as f:
                skip = set(json.load(f))
            bad = {str(p).rsplit('/', 1)[0] for p in images[used]} & skip
            assert not bad, f'{pairs_file} uses images from excluded rooms: {sorted(bad)}'
        self.images = [os.path.join(root, f'{p}.rgb.png') for p in images]
        logger.info(f'{len(self.before)} examples from {pairs_file} (run file {settings.get("run_file")}, '
                    f'seed {settings.get("seed")}, magnitude {settings.get("magnitude")}): '
                    f'{int((self.before == self.after).sum())} same-image, {len(used)} different images; '
                    f'motion divided by {self.scale.tolist()}')

    def __len__(self):
        return len(self.before)

    def __getitem__(self, index):
        before = Image.open(self.images[self.before[index]]).convert('RGB')
        after = Image.open(self.images[self.after[index]]).convert('RGB')
        if self.transform is not None:
            before, after = self.transform(before, after)
        return before, after, torch.from_numpy(self.actions[index])
