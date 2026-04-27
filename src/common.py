import os
import random

import numpy as np
import torch
import torch.nn.functional as F


def map_sequence(input_list):
    num_to_order = {}
    order = 0
    result = []
    for num in input_list:
        if num not in num_to_order:
            num_to_order[num] = order
            order += 1
        result.append(num_to_order[num])
    return result


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_target_prototypes(hidden_states_by_dialogue, mapped_targets, num_classes):
    prototypes = []
    vectors = []
    labels = []
    for class_id in range(num_classes):
        class_vectors = []
        for dialogue_index, target_id in enumerate(mapped_targets):
            if target_id != class_id:
                continue
            class_vectors.extend(hidden_states_by_dialogue[dialogue_index])
            vectors.extend(hidden_states_by_dialogue[dialogue_index])
            labels.extend([class_id] * len(hidden_states_by_dialogue[dialogue_index]))
        if class_vectors:
            prototype = torch.stack(class_vectors).mean(dim=0)
        else:
            prototype = torch.zeros_like(hidden_states_by_dialogue[0][0])
        prototypes.append(prototype)
    return torch.stack(prototypes), torch.stack(vectors), torch.tensor(labels)


def target_cl(hidden_states_by_dialogue, targets, config):
    target_to_id = {}
    next_target_id = 0
    for target in targets:
        if target not in target_to_id:
            target_to_id[target] = next_target_id
            next_target_id += 1
    mapped_targets = [target_to_id[target] for target in targets]
    num_classes = next_target_id
    prototypes, vectors, labels = compute_target_prototypes(
        hidden_states_by_dialogue,
        mapped_targets,
        num_classes,
    )
    vectors = F.normalize(vectors, p=2, dim=-1)
    prototypes = F.normalize(prototypes, dim=-1)
    similarities = torch.mm(vectors, prototypes.T)
    similarities /= float(config.pcl_temperature)
    labels = labels.to(config.device)
    return F.cross_entropy(similarities, labels)
