import json
import os.path
from typing import Optional

from torchvision.transforms import v2
import torch
from torchvision.datasets import CIFAR100, MNIST, CIFAR10, OxfordIIITPet
from torch import optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from sam import SAM
import timm
from timm.optim import muon
from Models import *
from Config import *
import bs_scheduler
# Initialize single-process distributed environment for Muon optimizer
def init_single_process_group():
    """Initialize a fake distributed environment for single-GPU/CPU training with Muon."""
    if not torch.distributed.is_initialized():
        try:
            # Initialize with gloo backend for CPU/single-GPU
            torch.distributed.init_process_group(
                backend='gloo',
                init_method='tcp://127.0.0.1:29500',
                world_size=1,
                rank=0
            )
            print("Initialized single-process distributed group for Muon optimizer")
        except Exception as e:
            print(f"Warning: Could not initialize distributed group: {e}")
            return False
    return True



def get_device(config:TrainingConfig)->str:
    if config.runtime_method == RuntimeMethod.AUTO:
        return torch.accelerator.is_available() and torch.accelerator.current_accelerator().type or "cpu" # type: ignore
    elif config.runtime_method == RuntimeMethod.GPU:
        device = "cuda"
        if(torch.cuda.is_available() == False):
            device = "cpu"
            print("GPU not available, switching to CPU")
    elif config.runtime_method == RuntimeMethod.MPS:
        device = "mps"
        if(torch.backends.mps.is_available() == False):
            device = "cpu"
            print("MPS not available, switching to CPU")
    else:
        device = "cpu"
    return device


def get_transforms(config:TrainingConfig)->v2.Compose:
    static_transforms = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    runtime_transforms = []
    for transform in config.transforms:
        if transform == TransformType.HORIZONTAL_FLIP:
            runtime_transforms.append(v2.RandomHorizontalFlip(0.5))
        elif transform == TransformType.VERTICAL_FLIP:
            runtime_transforms.append(v2.RandomVerticalFlip(0.5))
        elif transform == TransformType.RANDOM_CROP:
            resize_crop = config.resize_crop_size
            runtime_transforms.append(v2.RandomResizedCrop(size=resize_crop))
        elif transform == TransformType.GRAYSCALE:
            runtime_transforms.append(v2.RandomGrayscale())
        elif transform == TransformType.NORMALIZE:
            normalize_mean = config.normalize_mean
            normalize_std = config.normalize_std
            static_transforms.append(v2.Normalize(normalize_mean, normalize_std))
    return v2.Compose(static_transforms), v2.Compose(runtime_transforms)



def get_dataset(config: TrainingConfig, static_transforms:v2.Compose)->tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, int]:
    selected_dataset = config.dataset

    dataset_location = os.path.join(os.path.curdir, "datasets")
    print("Saving datasets to", dataset_location)
    if os.path.exists(dataset_location) is False:
        print("Creating datasets folder")
        os.makedirs(dataset_location)

    if selected_dataset == DatasetType.MNIST:
        train_set = MNIST(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = MNIST(dataset_location, download=True, train=False, transform=static_transforms)
        num_classes = 10
    elif selected_dataset == DatasetType.CIFAR10:
        train_set = CIFAR10(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = CIFAR10(dataset_location, download=True, train=False, transform=static_transforms)
        num_classes = 10
    elif selected_dataset == DatasetType.CIFAR100:
        train_set = CIFAR100(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = CIFAR100(dataset_location, download=True, train=False, transform=static_transforms)
        num_classes = 100
    elif selected_dataset == DatasetType.OXFORD_IIIT_PETS:
        train_set = OxfordIIITPet(dataset_location, download=True, split="trainval", transform=static_transforms)
        test_set = OxfordIIITPet(dataset_location, download=True, split="test", transform=static_transforms)
        num_classes = 37
    else:
        train_set = MNIST(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = MNIST(dataset_location, download=True, train=False, transform=static_transforms)
        num_classes = 10

    return train_set, test_set, num_classes

def get_loaders(config:TrainingConfig, train_set:torch.utils.data.Dataset, test_set:torch.utils.data.Dataset):
    batch_size_train = config.batch_size_train
    batch_size_test = config.batch_size_test
    shuffle = config.shuffle
    pin_memory = config.pin_memory
    dataloader_num_workers = config.dataloader_num_workers
    validation_split = config.validation_split

    if validation_split > 0:
        train_size = len(train_set)
        val_size = int(train_size * validation_split)
        train_set, val_set = torch.utils.data.random_split(train_set, [train_size - val_size, val_size])
        train_loader = DataLoader(train_set, batch_size=batch_size_train, shuffle=shuffle, pin_memory=pin_memory, num_workers=dataloader_num_workers, drop_last=True)
        val_loader = DataLoader(val_set, batch_size=batch_size_test, shuffle=False, pin_memory=pin_memory, num_workers=dataloader_num_workers)
    else:
        train_loader = DataLoader(train_set, batch_size=batch_size_train, shuffle=shuffle, pin_memory=pin_memory, num_workers=dataloader_num_workers, drop_last=True)
        val_loader = None

    
    test_loader = DataLoader(test_set, batch_size=batch_size_test, pin_memory=pin_memory)

    return train_loader, test_loader, val_loader



def get_model(config:TrainingConfig,num_classes:Optional[int])->Optional[torch.nn.Module]:
    selected_model = config.model
    selected_dataset = config.dataset

    if selected_model == ModelType.MLP:
        print("Using MLP")
        return MLP()
    elif selected_model == ModelType.LE_NET:
        print("Using LeNet")
        return LeNet()
    elif selected_model == ModelType.VGG16:
        print("Using VGG16")
        return VGG16()
    elif selected_model == ModelType.PRE_ACT_RESNET:
        print("Using PreActResNet")
        if selected_dataset == DatasetType.CIFAR10:
            return PreActResNet18(10)
        elif selected_dataset == DatasetType.CIFAR100:
            return PreActResNet18(100)
        else:
            return None
    else:
        return timm.create_model(selected_model, pretrained=False,num_classes=num_classes)


def get_optimizer(config:TrainingConfig, model:torch.nn.Module, device:torch.device)->torch.optim.Optimizer:
    selected_optimizer = config.optimizer

    learning_rate = config.learning_rate

    if selected_optimizer == OptimizerType.SGD:
        print("Using SETTINGS_OPTIMIZER_SGD")
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    elif selected_optimizer == OptimizerType.SGD_MOMENTUM:
        print("Using SETTINGS_OPTIMIZER_SGD_MOMENTUM")
        current_momentum = config.momentum
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=current_momentum,nesterov=config.nesterov)
    elif selected_optimizer == OptimizerType.SGD_WEIGHT_DECAY:
        print("Using SETTINGS_OPTIMIZER_SGD_WEIGHT_DECAY")
        decay = config.weight_decay
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=decay)
    elif selected_optimizer == OptimizerType.ADAM:
        print("Using SETTINGS_OPTIMIZER_ADAM")
        current_optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif selected_optimizer == OptimizerType.ADAM_W:
        print("Using SETTINGS_OPTIMIZER_ADAM_W")
        current_optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    elif selected_optimizer == OptimizerType.RMS_PROP:
        print("Using SETTINGS_OPTIMIZER_RMS_PROP")
        current_optimizer = optim.RMSprop(model.parameters(), lr=learning_rate)
    elif selected_optimizer == OptimizerType.MUON:
        print("Using MUON optimizer")
        current_optimizer = muon.Muon(model.parameters(), lr=learning_rate, momentum=config.momentum, nesterov=config.nesterov)

    
    elif selected_optimizer == OptimizerType.SAM:
        print("Using SETTINGS_OPTIMIZER_SAM")
        current_optimizer = SAM(model.parameters(),optim.SGD(model.parameters(), lr=learning_rate, momentum=config.momentum,nesterov=config.nesterov))
        
    else:
        print("Using SETTINGS_OPTIMIZER_SGD")
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    

    return current_optimizer



def get_scheduler(config:TrainingConfig, optimizer:torch.optim.Optimizer)->Optional[torch.optim.lr_scheduler.LRScheduler]:
    selected_scheduler = config.scheduler

    if selected_scheduler == SchedulerType.STEP_LR:
        step_size = config.step_size
        gamma = config.gamma
        current_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif selected_scheduler == SchedulerType.REDUCE_LR_ON_PLATEAU:
        current_scheduler = ReduceLROnPlateau(optimizer)
    else:
        current_scheduler = None

    return current_scheduler

def get_batch_size_scheduler(config:TrainingConfig, train_loader:DataLoader)->Optional[bs_scheduler.BSScheduler]:
    selected_batch_size_scheduler = config.batch_size_scheduler
    if selected_batch_size_scheduler == BatchSizeSchedulerType.NONE:
        return None
    elif selected_batch_size_scheduler == BatchSizeSchedulerType.LINEAR:
        return bs_scheduler.LinearBS(train_loader, max_batch_size=config.max_batch_size, min_batch_size=config.min_batch_size)
    elif selected_batch_size_scheduler == BatchSizeSchedulerType.INCREASE_ON_PLATEAU:
        return bs_scheduler.IncreaseBSOnPlateau(train_loader, max_batch_size=config.max_batch_size, min_batch_size=config.min_batch_size)
    elif selected_batch_size_scheduler == BatchSizeSchedulerType.STEP:
        return bs_scheduler.StepBS(train_loader, step_size=config.bs_step_size, gamma=config.bs_gamma, max_batch_size=config.max_batch_size, min_batch_size=config.min_batch_size)
    elif selected_batch_size_scheduler == BatchSizeSchedulerType.COSINE_ANNEALING:
        return bs_scheduler.CosineAnnealingBS(train_loader, total_iters=config.bs_total_iters, max_batch_size=config.max_batch_size, min_batch_size=config.min_batch_size)

def get_early_stopping(config:TrainingConfig)->list:
    if config.early_stopping:
        early_stopping_patience = config.early_stopping_patience
        return [True, early_stopping_patience, float("inf"), early_stopping_patience]
    else:
        return [False]



def get_config()->TrainingConfig:
    if os.path.exists("config.json"):
        with open("config.json") as file:
            config = json.load(file)
        return TrainingConfig(**config)
    else:
        return DEFAULT_CONFIG
