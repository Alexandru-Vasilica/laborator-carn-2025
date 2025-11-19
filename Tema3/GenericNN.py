import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

from ArgumentParser import *
from Config import *
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.backends import cudnn
from torch import GradScaler
from tqdm import tqdm

import os


try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with 'pip install wandb' to enable logging.")

class SimpleCachedDataset(Dataset):
    def __init__(self, dataset, runtime_transforms:v2.Compose=None):
        # Runtime transforms are not implemented in this simple cached dataset.
        self.data = tuple([x for x in dataset])
        self.runtime_transforms = runtime_transforms
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.runtime_transforms(self.data[index]) if self.runtime_transforms is not None else self.data[index]

def test_nn(config:TrainingConfig):
    # Initialize wandb if enabled
    use_wandb = config.use_wandb and WANDB_AVAILABLE
    if config.use_wandb and not WANDB_AVAILABLE:
        print("Warning: wandb logging requested but wandb is not installed. Continuing without logging.")
    
    if use_wandb:
        wandb_config = config.to_dict()
        wandb.init(
            project=config.wandb_project,
            config=wandb_config,
        )

    device_name = get_device(config)
    device = torch.device(device_name)
    cudnn.benchmark = True
    enable_half = True
    if device_name != "cuda":
        enable_half = False  # Disable for non-cuda, it is slower!
    scaler = GradScaler(device_name, enabled=enable_half)
    num_classes = get_num_classes(config)
    static_transforms, runtime_transforms, mixup_cutmix_transforms, test_transforms = get_transforms(config, num_classes)

    train_set, test_set = get_dataset(config, static_transforms, test_transforms)
    train_set = SimpleCachedDataset(train_set, runtime_transforms)
    test_set = SimpleCachedDataset(test_set)

   

    train_loader, test_loader, val_loader = get_loaders(config, train_set, test_set)

    
    bs_scheduler = get_batch_size_scheduler(config, train_loader)

    if not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir, exist_ok=True)
   

    model = get_model(config,num_classes=num_classes)
    if model is None:
        print("No model selected, exiting...")
        if use_wandb:
            wandb.finish()
        return
    model.to(device)
    model = torch.jit.script(model)
    

    
    # Use label smoothing if configured
    label_smoothing = config.label_smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if label_smoothing > 0:
        print(f"Using label smoothing: {label_smoothing}")

    optimizer = get_optimizer(config, model)

    scheduler = get_scheduler(config, optimizer)

    early_stopping = get_early_stopping(config)

    def train():
        model.train()
        correct = 0
        total = 0
        running_loss = 0.0
        num_batches = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            # Apply MixUp/CutMix transforms if available
            if mixup_cutmix_transforms is not None:
                inputs, targets = mixup_cutmix_transforms(inputs, targets)

            if config.optimizer == OptimizerType.SAM:
                # SAM requires a closure that computes loss and gradients
                def closure():
                    optimizer.zero_grad()
                    with torch.autocast(device.type, enabled=enable_half):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                    scaler.scale(loss).backward()
                    return loss
                
                # For SAM, get outputs for accuracy calculation
                with torch.autocast(device.type, enabled=enable_half):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                
                scaler.step(optimizer, closure=closure)
                scaler.update()
                optimizer.zero_grad()
            else:
                # Standard optimizer path
                optimizer.zero_grad()
                with torch.autocast(device.type, enabled=enable_half):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            predicted = outputs.argmax(1)
            total += targets.size(0)
            
            # Handle both hard labels (1D) and soft labels (2D from mixup/cutmix)
            if targets.dim() == 1:
                # Hard labels (normal case)
                correct += predicted.eq(targets).sum().item()
            else:
                # Soft labels - compare with argmax of target distribution
                target_labels = targets.argmax(1)
                correct += predicted.eq(target_labels).sum().item()
            
            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / num_batches
        accuracy =  correct / total
        return accuracy, avg_loss

    @torch.inference_mode()
    def val(loader:DataLoader):
        model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        num_batches = 0

        for inputs, targets in loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=enable_half):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            predicted = outputs.argmax(1)
            total += targets.size(0)
            
            # Handle both hard labels (1D) and soft labels (2D from mixup/cutmix)
            if targets.dim() == 1:
                # Hard labels (normal case)
                correct += predicted.eq(targets).sum().item()
            else:
                # Soft labels - compare with argmax of target distribution
                target_labels = targets.argmax(1)
                correct += predicted.eq(target_labels).sum().item()
            
            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / num_batches
        accuracy =  correct / total
        return accuracy, avg_loss
    
    def val_with_tta(loader: DataLoader, num_augmentations: int = 8):
        model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        num_batches = 0

       
        tta_transforms = [
            v2.Compose([v2.Identity()]),
            v2.Compose([v2.RandomHorizontalFlip(p=1.0)]),
            v2.Compose([v2.RandomCrop(config.resize_crop_size, padding=4)]),
            v2.Compose([v2.RandomCrop(config.resize_crop_size, padding=4), v2.RandomHorizontalFlip(p=1.0)]),
            v2.Compose([v2.ColorJitter(0.1, 0.1, 0.1, 0.1)]),
            v2.Compose([v2.ColorJitter(0.1, 0.1, 0.1, 0.1), v2.RandomHorizontalFlip(p=1.0)]),
            v2.Compose([v2.CenterCrop(config.resize_crop_size)]),
            v2.Compose([v2.CenterCrop(config.resize_crop_size), v2.RandomHorizontalFlip(p=1.0)]),
        ]

        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs_list = []

            with torch.no_grad():
                for t in tta_transforms[:num_augmentations]:

                    aug_inputs = t(inputs)

                    with torch.autocast(device.type, enabled=enable_half):
                        out = model(aug_inputs)
                    
                    outputs_list.append(out)

          
            avg_outputs = torch.stack(outputs_list).mean(dim=0)

            loss = criterion(avg_outputs, targets)
            running_loss += loss.item()
            num_batches += 1

            pred = avg_outputs.argmax(dim=1)

            if targets.dim() == 2:
                targets = targets.argmax(dim=1)

            correct += (pred == targets).sum().item()
            total += targets.size(0)

        return correct / total, running_loss / num_batches

   

    best = 0.0
    epochs = list(range(config.epochs))


    with tqdm(epochs) as tbar:
        for epoch in tbar:
            train_acc, train_loss = train()

            val_acc, val_loss = val(val_loader if val_loader is not None else test_loader)
            if val_acc > best:
                best = val_acc
                torch.save(model.state_dict(), os.path.join(config.output_dir, "best_model.pth"))
                if use_wandb:
                    # Log best model to wandb
                    wandb.run.summary["best_val_accuracy"] = best
                    wandb.run.summary["best_epoch"] = epoch
                
            tbar.set_description(f"Train: {train_acc:.4f}, Val: {val_acc:.4f}, Best: {best:.4f}")

            # Log metrics to wandb
            if use_wandb and (epoch % config.wandb_log_frequency == 0):
                log_dict = {
                    "epoch": epoch,
                    "train/accuracy": train_acc,
                    "train/loss": train_loss,
                    "val/accuracy": val_acc,
                    "val/loss": val_loss,
                    "best_val_accuracy": best,
                }
                
                # Log learning rate (handle SAM optimizer which wraps another optimizer)
                try:
                    if hasattr(optimizer, 'optim'):
                        # SAM from sam package uses 'optim' attribute
                        log_dict["learning_rate"] = optimizer.optim.param_groups[0]['lr']
                    elif hasattr(optimizer, 'base_optimizer'):
                        log_dict["learning_rate"] = optimizer.base_optimizer.param_groups[0]['lr']
                    else:
                        log_dict["learning_rate"] = optimizer.param_groups[0]['lr']
                except (KeyError, AttributeError):
                    pass  # Skip if learning rate not available
                
                # Log batch size if bs_scheduler is available
                if bs_scheduler is not None:
                    log_dict["batch_size"] = train_loader.batch_size
                
                wandb.log(log_dict)

            # Early stopping mechanism
            # 1. Check accuracy threshold (stop if reached)
            if early_stopping["enabled_accuracy"]:
                if val_acc >= early_stopping["accuracy_threshold"]:
                    print(f"\nEarly stopping triggered! Validation accuracy {val_acc:.4f} reached threshold {early_stopping['accuracy_threshold']:.4f}")
                    if use_wandb:
                        wandb.run.summary["early_stopped"] = True
                        wandb.run.summary["early_stopped_reason"] = "accuracy_threshold"
                        wandb.run.summary["early_stopped_epoch"] = epoch
                    break
            
            # 2. Check loss plateau (stop if no improvement)
            if early_stopping["enabled_loss"]:
                if val_loss < early_stopping["best_loss"]:
                    # Improvement in loss
                    early_stopping["best_loss"] = val_loss
                    early_stopping["counter"] = early_stopping["patience"]
                else:
                    # No improvement
                    early_stopping["counter"] -= 1
                    if early_stopping["counter"] == 0:
                        print(f"\nEarly stopping triggered! No improvement in loss for {early_stopping['patience']} epochs.")
                        if use_wandb:
                            wandb.run.summary["early_stopped"] = True
                            wandb.run.summary["early_stopped_reason"] = "loss_plateau"
                            wandb.run.summary["early_stopped_epoch"] = epoch
                        break

           
            if scheduler is not None:
                # ReduceLROnPlateau requires a metric, other schedulers don't
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            
            if bs_scheduler is not None:
         
                if config.batch_size_scheduler == BatchSizeSchedulerType.INCREASE_ON_PLATEAU:
                    bs_scheduler.step(metrics=val_loss)
                else:
                    bs_scheduler.step()
    
    model.load_state_dict(torch.load(os.path.join(config.output_dir, "best_model.pth")))
    
    # Always use TTA for final test evaluation if enabled
    if config.use_tta:
        print(f"\nEvaluating with Test-Time Augmentation ({config.tta_num_augmentations} augmentations)...")
        test_acc, test_loss = val_with_tta(test_loader, num_augmentations=config.tta_num_augmentations)
        print(f"Test Accuracy (TTA): {test_acc:.4f}, Test Loss (TTA): {test_loss:.4f}")
    else:
        test_acc, test_loss = val(test_loader)
        print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")
    
    if use_wandb:
        wandb.run.summary["test_accuracy"] = test_acc
        wandb.run.summary["test_loss"] = test_loss

    
    # Finish wandb run
    if use_wandb:
        wandb.finish()

