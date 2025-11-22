import json
import os.path
from typing import Optional

from torchvision.transforms import v2
import torch
from torchvision.datasets import CIFAR100, MNIST, CIFAR10, OxfordIIITPet
from torch import optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR, CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from sam import SAM
import timm
from timm.optim import muon
from Models import *
from Config import *
import bs_scheduler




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


def get_transforms(config:TrainingConfig, num_classes:int)->tuple[v2.Compose, Optional[v2.Compose], Optional[v2.Compose]]:
   
    static_transforms = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    test_transforms = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    runtime_transforms = []
    mixup_cutmix_transforms = []

    
    for transform in config.transforms:
        if transform == TransformType.HORIZONTAL_FLIP:
            runtime_transforms.append(v2.RandomHorizontalFlip(0.5))
        elif transform == TransformType.VERTICAL_FLIP:
            runtime_transforms.append(v2.RandomVerticalFlip(0.5))
        elif transform == TransformType.RESIZE:
            resize_size = config.resize_size
            static_transforms.append(v2.Resize(size=resize_size, antialias=True))
            test_transforms.append(v2.Resize(size=resize_size, antialias=True))
            print(f"Using Resize with size={resize_size}")
        elif transform == TransformType.CROP:
            crop_size = config.resize_crop_size
            runtime_transforms.append(v2.RandomCrop(size=crop_size, padding=4))
        elif transform == TransformType.GRAYSCALE:
            runtime_transforms.append(v2.RandomGrayscale())
        elif transform == TransformType.MIXUP:
            # MixUp operates on batches, not individual samples
            mixup_alpha = config.mixup_alpha
            mixup_cutmix_transforms.append(v2.MixUp(alpha=mixup_alpha, num_classes=num_classes))
            print(f"Using MixUp with alpha={mixup_alpha}")
        elif transform == TransformType.CUTMIX:
            # CutMix operates on batches, not individual samples
            cutmix_alpha = config.cutmix_alpha
            mixup_cutmix_transforms.append(v2.CutMix(alpha=cutmix_alpha, num_classes=num_classes))
            print(f"Using CutMix with alpha={cutmix_alpha}")
     
        elif transform == TransformType.ERASE:
            runtime_transforms.append(v2.RandomErasing(scale=(0.01, 0.15), value=0.5, inplace=True))
        elif transform == TransformType.PAD:
            runtime_transforms.append(v2.Pad(padding=4, fill=0.5))
        elif transform == TransformType.COLOR_JITTER:
            runtime_transforms.append(v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02))
        
    if TransformType.NORMALIZE in config.transforms:
        normalize_mean = config.normalize_mean
        normalize_std = config.normalize_std
        test_transforms.append(v2.Normalize(mean=normalize_mean, std=normalize_std, inplace=True))
        runtime_transforms.append(v2.Normalize(mean=normalize_mean, std=normalize_std, inplace=True))
    return (
        v2.Compose(static_transforms), 
        v2.Compose(runtime_transforms) if len(runtime_transforms) > 0 else None,
        v2.Compose(mixup_cutmix_transforms) if len(mixup_cutmix_transforms) > 0 else None,
        v2.Compose(test_transforms) if len(test_transforms) > 0 else None
    )


def get_num_classes(config:TrainingConfig)->int:
    selected_dataset = config.dataset
    if selected_dataset == DatasetType.MNIST:
        return 10
    elif selected_dataset == DatasetType.CIFAR10:
        return 10
    elif selected_dataset == DatasetType.CIFAR100:
        return 100
    elif selected_dataset == DatasetType.OXFORD_IIIT_PETS:
        return 37
    else:
        return None



def get_dataset(config: TrainingConfig, static_transforms:v2.Compose, test_transforms:v2.Compose)->tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, int]:
    selected_dataset = config.dataset

    dataset_location = os.path.join(os.path.curdir, "datasets")
    print("Saving datasets to", dataset_location)
    if os.path.exists(dataset_location) is False:
        print("Creating datasets folder")
        os.makedirs(dataset_location)

    if selected_dataset == DatasetType.MNIST:
        train_set = MNIST(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = MNIST(dataset_location, download=True, train=False, transform=test_transforms)
      
    elif selected_dataset == DatasetType.CIFAR10:
        train_set = CIFAR10(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = CIFAR10(dataset_location, download=True, train=False, transform=test_transforms)
    elif selected_dataset == DatasetType.CIFAR100:
        train_set = CIFAR100(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = CIFAR100(dataset_location, download=True, train=False, transform=test_transforms)
    elif selected_dataset == DatasetType.OXFORD_IIIT_PETS:
        train_set = OxfordIIITPet(dataset_location, download=True, split="trainval", transform=static_transforms)
        test_set = OxfordIIITPet(dataset_location, download=True, split="test", transform=test_transforms)
    else:
        train_set = MNIST(dataset_location, download=True, train=True, transform=static_transforms)
        test_set = MNIST(dataset_location, download=True, train=False, transform=test_transforms)

    return train_set, test_set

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
   

    if selected_model == ModelType.MLP:
        print("Using MLP")
        return MLP(output_size=num_classes)
    elif selected_model == ModelType.LE_NET:
        print("Using LeNet")
        return LeNet()
    elif selected_model == ModelType.VGG16:
        print("Using VGG16")
        return VGG16()
    elif selected_model == ModelType.PRE_ACT_RESNET_18:
        print("Using PreActResNet18")
        return PreActResNet18(num_classes)
    elif selected_model == ModelType.PRE_ACT_RESNET_34:
        print("Using PreActResNet34")
        return PreActResNet34(num_classes)
    elif selected_model == ModelType.PRE_ACT_RESNET_50:
        print("Using PreActResNet50")
        return PreActResNet50(num_classes)
    elif selected_model == ModelType.PRE_ACT_RESNET_101:
        print("Using PreActResNet101")
        return PreActResNet101(num_classes)
    elif selected_model == ModelType.PRE_ACT_RESNET_152:
        print("Using PreActResNet152")
        return PreActResNet152(num_classes)
    elif selected_model == ModelType.WIDE_RESNET_28:
        print("Using WideResNet28_10")
        return WideResNet28_10(num_classes)
    elif selected_model == ModelType.RESNET26D_CIFAR:
        print("Using Resnet26D_CIFAR")
        model = timm.create_model("resnet26d", pretrained=False, num_classes=num_classes,drop_path_rate=config.drop_path_rate)
        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        return model
    else:
        # For timm models, support drop_path_rate
        drop_path_rate = config.drop_path_rate
        if drop_path_rate > 0:
           
            return timm.create_model(selected_model, pretrained=False, num_classes=num_classes, drop_path_rate=drop_path_rate)
        else:
            return timm.create_model(selected_model, pretrained=False, num_classes=num_classes)


def get_optimizer(config:TrainingConfig, model:torch.nn.Module)->torch.optim.Optimizer:
    selected_optimizer = config.optimizer

    learning_rate = config.learning_rate

    if selected_optimizer == OptimizerType.SGD:
        print("Using SETTINGS_OPTIMIZER_SGD")
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    elif selected_optimizer == OptimizerType.SGD_MOMENTUM:
        print("Using SETTINGS_OPTIMIZER_SGD_MOMENTUM")
        current_momentum = config.momentum
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=current_momentum,nesterov=config.nesterov,weight_decay=config.weight_decay)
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
        base_optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=config.momentum,nesterov=config.nesterov)
        current_optimizer = SAM(model.parameters(), base_optimizer)
        
    else:
        print("Using SETTINGS_OPTIMIZER_SGD")
        current_optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    

    return current_optimizer



def get_scheduler(config:TrainingConfig, optimizer:torch.optim.Optimizer)->Optional[torch.optim.lr_scheduler.LRScheduler]:
    selected_scheduler = config.scheduler

    # For SAM optimizer, we need to use the base optimizer for the scheduler
    actual_optimizer = optimizer

    if hasattr(optimizer, 'optim'):
        # SAM from the sam package uses 'optim' attribute
        actual_optimizer = optimizer.optim

    if selected_scheduler == SchedulerType.STEP_LR:
        step_size = config.step_size
        gamma = config.gamma
        current_scheduler = StepLR(actual_optimizer, step_size=step_size, gamma=gamma)
    elif selected_scheduler == SchedulerType.REDUCE_LR_ON_PLATEAU:
        current_scheduler = ReduceLROnPlateau(actual_optimizer)
    elif selected_scheduler == SchedulerType.COSINE_ANNEALING:
        t_max = config.cosine_t_max if config.cosine_t_max is not None else config.epochs
        eta_min = config.cosine_eta_min
        current_scheduler = CosineAnnealingLR(actual_optimizer, T_max=t_max, eta_min=eta_min)
        print(f"Using CosineAnnealingLR with T_max={t_max}, eta_min={eta_min}")
    elif selected_scheduler == SchedulerType.COSINE_ANNEALING_WARM_RESTARTS:
        t_0 = config.cosine_t_0
        t_mult = config.cosine_t_mult
        eta_min = config.cosine_eta_min
        current_scheduler = CosineAnnealingWarmRestarts(actual_optimizer, T_0=t_0, T_mult=t_mult, eta_min=eta_min)
        print(f"Using CosineAnnealingWarmRestarts with T_0={t_0}, T_mult={t_mult}, eta_min={eta_min}")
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

def get_early_stopping(config:TrainingConfig)->dict:
  
    return {
        "enabled_loss": config.early_stopping,
        "enabled_accuracy": config.early_stopping_accuracy_threshold is not None,
        "patience": config.early_stopping_patience if config.early_stopping else 0,
        "best_loss": float("inf"),
        "counter": config.early_stopping_patience if config.early_stopping else 0,
        "accuracy_threshold": config.early_stopping_accuracy_threshold
    }



def get_config()->TrainingConfig:
    if os.path.exists("config.json"):
        with open("config.json") as file:
            config = json.load(file)
        return TrainingConfig(**config)
    else:
        return DEFAULT_CONFIG


def get_config_from_wandb()->TrainingConfig:
  
    try:
        import wandb
    except ImportError:
        raise ImportError("wandb is required for sweep functionality. Install with 'pip install wandb'")
    

    config_dict = dict(wandb.config)
    
   
    config_dict['use_wandb'] = True
    
    return TrainingConfig(**config_dict)