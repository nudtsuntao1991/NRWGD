# from torch.utils.data import Dataset
# from PIL import Image
# import numpy as np
# import os
# import pickle
# from torch.utils.data import DataLoader
# import torchvision.transforms as tfs
# from .distributed_dataset import distributed_dataset


# class TinyImageNet(Dataset):
#     def __init__(self, root='./data', train=True, transform=None):
#         root = os.path.join(root, 'tiny-imagenet')
#         if train:
#             root = os.path.join(root, 'tiny-imagenet_train.pkl')
#         else:
#             root = os.path.join(root, 'tiny-imagenet_val.pkl')
#         with open(root, 'rb') as f:
#             dat = pickle.load(f)
#         self.data = dat['data']
#         self.targets = dat['targets']
#         self.transform = transform

#     def __getitem__(self, item):
#         data, targets = Image.fromarray(self.data[item]), self.targets[item]
#         if self.transform is not None:
#             data = self.transform(data)
#         return data, targets

#     def __len__(self):
#         return len(self.data)


# def tiny_imagenet(rank, split=None,
#                   batch_size=None, transforms=None
#                   , test_batch_size=64, is_distribute=True, seed=777, path="../data", **kwargs):
#     if transforms is None:
#         transforms = tfs.Compose([
#             tfs.ToTensor(),
#         ])
#     if batch_size is None:
#         batch_size = 1
#     if split is None:
#         split = [1.0]
#     if not os.path.exists(path):
#         os.mkdir(path)
#     train_set = TinyImageNet(path, True, transforms)
#     test_set = TinyImageNet(path, False, transforms)
#     if is_distribute:
#         train_set = distributed_dataset(train_set, split, rank, seed=seed)
#     train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
#     test_loader = DataLoader(test_set, batch_size=test_batch_size, drop_last=True)
#     return train_loader, test_loader, (3, 64, 64), 200

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as tfs
from .distributed_dataset import distributed_dataset


class TinyImageNet(Dataset):
    def __init__(self, root='./data', train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.samples = []
        self.class_to_idx = self._load_class_mapping()

        if train:
            self._load_train_samples()
        else:
            self._load_val_samples()

        self.targets = [label for _, label in self.samples]

    def _load_class_mapping(self):
        wnids_path = os.path.join(self.root, 'wnids.txt')
        if not os.path.exists(wnids_path):
            raise FileNotFoundError(
                f"Cannot find wnids.txt at: {wnids_path}\n"
                f"Please set 'path' to the Tiny-ImageNet root directory "
                f"(the folder containing train/, val/, optionally test/, wnids.txt, etc.)."
            )

        with open(wnids_path, 'r') as f:
            class_ids = [line.strip() for line in f if line.strip()]

        return {cls_name: idx for idx, cls_name in enumerate(class_ids)}

    def _load_images_from_class_dirs(self, base_dir):
        samples = []
        for cls_name in sorted(os.listdir(base_dir)):
            cls_dir = os.path.join(base_dir, cls_name)
            img_dir = os.path.join(cls_dir, 'images')

            if not os.path.isdir(img_dir):
                continue
            if cls_name not in self.class_to_idx:
                continue

            label = self.class_to_idx[cls_name]
            for img_name in sorted(os.listdir(img_dir)):
                if img_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                    img_path = os.path.join(img_dir, img_name)
                    samples.append((img_path, label))
        return samples

    def _load_train_samples(self):
        train_dir = os.path.join(self.root, 'train')
        if not os.path.exists(train_dir):
            raise FileNotFoundError(f"Cannot find training directory: {train_dir}")

        self.samples.extend(self._load_images_from_class_dirs(train_dir))

    def _load_val_samples(self):
        val_dir = os.path.join(self.root, 'val')
        if not os.path.exists(val_dir):
            raise FileNotFoundError(f"Cannot find validation directory: {val_dir}")

        # Case 1: official Tiny-ImageNet val structure
        # val/images/*.JPEG + val_annotations.txt
        img_dir = os.path.join(val_dir, 'images')
        anno_file = os.path.join(val_dir, 'val_annotations.txt')

        if os.path.isdir(img_dir) and os.path.exists(anno_file):
            img_to_class = {}
            with open(anno_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        img_name, cls_name = parts[0], parts[1]
                        img_to_class[img_name] = cls_name

            for img_name in sorted(os.listdir(img_dir)):
                if not img_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                    continue
                if img_name not in img_to_class:
                    continue

                cls_name = img_to_class[img_name]
                if cls_name not in self.class_to_idx:
                    continue

                label = self.class_to_idx[cls_name]
                img_path = os.path.join(img_dir, img_name)
                self.samples.append((img_path, label))
            return

        # Case 2: reorganized val structure
        # val/<class>/images/*.JPEG
        reorganized_samples = self._load_images_from_class_dirs(val_dir)
        if len(reorganized_samples) > 0:
            self.samples.extend(reorganized_samples)
            return

        raise FileNotFoundError(
            f"Cannot parse validation set under: {val_dir}\n"
            f"Expected either:\n"
            f"  1) {val_dir}/images + {val_dir}/val_annotations.txt\n"
            f"  2) {val_dir}/<class>/images/*.JPEG"
        )

    def __getitem__(self, item):
        img_path, target = self.samples[item]
        data = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            data = self.transform(data)
        return data, target

    def __len__(self):
        return len(self.samples)


def tiny_imagenet(rank, split=None,
                  batch_size=None, transforms=None,
                  test_batch_size=64, is_distribute=True, seed=777,
                  path="../data", **kwargs):
    if transforms is None:
        train_transform = tfs.Compose([
            tfs.ToTensor(),
        ])
        test_transform = tfs.Compose([
            tfs.ToTensor(),
        ])
    else:
        train_transform = transforms
        test_transform = tfs.Compose([
            tfs.ToTensor(),
        ])

    if batch_size is None:
        batch_size = 1

    if split is None:
        split = [1.0]

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset path does not exist: {path}\n"
            f"Please set 'path' to the Tiny-ImageNet root directory."
        )

    train_set = TinyImageNet(path, train=True, transform=train_transform)
    test_set = TinyImageNet(path, train=False, transform=test_transform)

    if is_distribute:
        train_set = distributed_dataset(train_set, split, rank, seed=seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    test_loader = DataLoader(
        test_set,
        batch_size=test_batch_size,
        shuffle=False,
        drop_last=False
    )

    return train_loader, test_loader, (3, 64, 64), 200