# from torch.utils.data import Dataset
# from typing import Tuple, Any
# import random


# class DistributedDataset(Dataset):
#     def __init__(self, dataset: Dataset, index):
#         super().__init__()
#         self.dataset = dataset
#         self.index = index

#     def __getitem__(self, item):
#         return self.dataset.__getitem__(self.index[item])

#     def __len__(self):
#         return len(self.index)


# def distributed_dataset(dataset: Dataset, split: Any, rank: int, size: int = None, seed: int = 777):
#     if size is None:
#         size = len(dataset)
#     random.seed(seed)
#     indexes = [x for x in range(size)]
#     random.shuffle(indexes)
#     indexes_list = []
#     for s in split:
#         indexes_list.append(indexes[:int(s * size)])
#         indexes = indexes[int(s * size):]
#     return DistributedDataset(dataset, indexes_list[rank])

###############################################################################################non-iid

# from torch.utils.data import Dataset  
# from typing import Tuple, Any, List  
# import random  
# from collections import defaultdict  

# class DistributedDataset(Dataset):  
#     def __init__(self, dataset: Dataset, index):  
#         super().__init__()  
#         self.dataset = dataset  
#         self.index = index  

#     def __getitem__(self, item):  
#         return self.dataset.__getitem__(self.index[item])  

#     def __len__(self):  
#         return len(self.index)  

# def check_duplicates(indexes_list):
#     # 检查每个rank内部是否有重复样本
#     for i, rank_samples in enumerate(indexes_list):
#         if len(rank_samples) != len(set(rank_samples)):  # 如果rank内样本数量和去重后的数量不同，说明有重复
#             print(f"Duplicate samples found within rank {i}")
#             return False  # 如果发现rank内部有重复，返回False

#     # 将所有rank的样本集合存入一个列表
#     all_samples = []
#     for rank_samples in indexes_list:
#         all_samples.append(rank_samples)

#     # 比较每两个rank之间的样本集合是否有交集
#     for i in range(len(all_samples)):
#         for j in range(i + 1, len(all_samples)):
#             if any(item in all_samples[i] for item in all_samples[j]):
#                 print(f"Duplicate samples found between rank {i} and rank {j}")
#                 return False  # 如果发现重复，返回False

#     print("No duplicates found across ranks.")
#     return True  # 如果没有重复，返回True


# def distributed_dataset(dataset: Dataset, split: Any, rank: int, size: int = None, seed: int = 777):
#     if size is None:
#         size = len(dataset)

#     random.seed(seed)
#     # Step 1: Collect samples by class
#     class_samples = defaultdict(list)
#     for idx in range(size):
#         label = dataset[idx][1]  # Assuming dataset[idx] returns (data, label)
#         class_samples[label].append(idx)

#     # total_samples_per_rank = int(size / len(split))

#     # Step 3: Ensure each rank gets a different preference of classes
#     all_classes = list(class_samples.keys())  # Get all class labels
#     random.shuffle(all_classes)  # Shuffle classes to ensure different order each time

#     indexes_list = []
#     used_samples = set()  # To track all samples that have been assigned

#     idexes_remain = [x for x in range(size)]
#     random.shuffle(idexes_remain)
#     count = 0
#     for s in split:
#         total_samples_per_rank = int(size * s)
#         rank_samples = set()  # Use a set to prevent duplicate indices
        
#         # Select samples for this rank
#         if count < len(all_classes):
#             specific_class = all_classes[count]
#             # target_samples = [idx for idx in class_samples[specific_class] if idx not in used_samples]
#             target_samples = [idx for idx in class_samples[specific_class] if idx in idexes_remain]

#             # Ensure we only select as many samples as available
#             num_samples_to_select = min(len(target_samples), total_samples_per_rank // 2)  #\rho=0.5
#             rank_samples.update(target_samples[:num_samples_to_select])  # Add selected samples to rank_samples
#             used_samples.update(target_samples[:num_samples_to_select])  # Mark these samples as used

#             idexes_remain = [idx for idx in idexes_remain if idx not in used_samples]

#         print(len(idexes_remain),len(rank_samples),total_samples_per_rank,count)

#         remaining_sample_count = total_samples_per_rank - len(rank_samples)
#         rank_samples.update(idexes_remain[:remaining_sample_count])
#         used_samples.update(idexes_remain[:remaining_sample_count])
#         idexes_remain = [idx for idx in idexes_remain if idx not in used_samples]
#         # Remove already selected samples (from used_samples)

#         indexes_list.append(list(rank_samples))  # Convert to list for returning
#         count += 1
#     # print(rank, len(indexes_list[rank]), indexes_list[rank])
#     # Check for duplicates across ranks and within ranks

#     return DistributedDataset(dataset, indexes_list[rank])




###########################################################################################revision change hete

from torch.utils.data import Dataset
from typing import Any, List
import random
from collections import defaultdict


class DistributedDataset(Dataset):
    def __init__(self, dataset: Dataset, index):
        super().__init__()
        self.dataset = dataset
        self.index = index

    def __getitem__(self, item):
        return self.dataset.__getitem__(self.index[item])

    def __len__(self):
        return len(self.index)


def check_duplicates(indexes_list):
    """检查各 rank 内部及 rank 之间是否有重复样本"""
    for i, rank_samples in enumerate(indexes_list):
        if len(rank_samples) != len(set(rank_samples)):
            print(f"Duplicate samples found within rank {i}")
            return False

    all_samples = [set(rank_samples) for rank_samples in indexes_list]

    for i in range(len(all_samples)):
        for j in range(i + 1, len(all_samples)):
            if all_samples[i] & all_samples[j]:  # 集合交集，比 any+in 更高效
                print(f"Duplicate samples found between rank {i} and rank {j}")
                return False

    print("No duplicates found across ranks.")
    return True


def distributed_dataset(
    dataset: Dataset,
    split: Any,
    rank: int,
    size: int = None,
    seed: int = 777,
    rho: float = 0.5,
):
    """
    Non-IID 数据划分。

    Args:
        dataset: 原始数据集，dataset[idx] 返回 (data, label)
        split:   各 rank 的数据占比列表，如 [0.3, 0.3, 0.4]
        rank:    当前进程的 rank 编号
        size:    使用的样本总数（默认为 len(dataset)）
        seed:    随机种子，保证所有 rank 划分一致
        rho:     Non-IID 程度，范围 [0.0, 1.0]
                   0.0 → 完全 IID（所有样本随机分配）
                   0.5 → 50% 偏好类 + 50% 随机
                   1.0 → 完全 Non-IID（尽可能只分配偏好类）
    """
    if size is None:
        size = len(dataset)

    random.seed(seed)

    # Step 1: 按类别收集样本索引
    class_samples = defaultdict(list)
    for idx in range(size):
        label = dataset[idx][1]
        class_samples[label].append(idx)

    # Step 2: 打乱类别顺序，决定各 rank 的偏好类
    all_classes = list(class_samples.keys())
    random.shuffle(all_classes)

    indexes_list = []
    used_samples = set()

    indexes_remain = list(range(size))
    random.shuffle(indexes_remain)

    for count, s in enumerate(split):
        total_samples_per_rank = int(size * s)
        rank_samples = set()

        # ---- 偏好类样本：占比 rho ----
        if count < len(all_classes):
            specific_class = all_classes[count]
            target_samples = [
                idx for idx in class_samples[specific_class]
                if idx in indexes_remain
            ]

            num_samples_to_select = min(
                len(target_samples),
                int(total_samples_per_rank * rho),  # 用 rho 控制偏好类占比
            )
            selected = target_samples[:num_samples_to_select]
            rank_samples.update(selected)
            used_samples.update(selected)

            indexes_remain = [
                idx for idx in indexes_remain if idx not in used_samples
            ]

        print(
            f"rank={count}, remain={len(indexes_remain)}, "
            f"preferred={len(rank_samples)}, total={total_samples_per_rank}, "
            f"rho={rho}"
        )

        # ---- 通用样本补齐：占比 1 - rho ----
        remaining_sample_count = total_samples_per_rank - len(rank_samples)
        fill_samples = indexes_remain[:remaining_sample_count]
        rank_samples.update(fill_samples)
        used_samples.update(fill_samples)
        indexes_remain = indexes_remain[remaining_sample_count:]  # 直接截断，更高效

        indexes_list.append(sorted(rank_samples))  # 排序保证确定性
        count += 1

    return DistributedDataset(dataset, indexes_list[rank])
