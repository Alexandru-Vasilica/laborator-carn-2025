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
import time
import os

class SimpleCachedDataset(Dataset):
    def __init__(self, dataset, runtime_transforms:v2.Compose):
        # Runtime transforms are not implemented in this simple cached dataset.
        self.data = tuple([x for x in dataset])
        self.runtime_transforms = runtime_transforms
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.runtime_transforms(self.data[index])

def test_nn(config:TrainingConfig):

    device_name = get_device(config)
    device = torch.device(device_name)
    cudnn.benchmark = True
    pin_memory = True
    enable_half = True
    if device_name != "cuda":
        enable_half = False  # Disable for non-cuda, it is slower!
    scaler = GradScaler(device_name, enabled=enable_half)

    static_transforms, runtime_transforms = get_transforms(config)

    train_set, test_set, num_classes = get_dataset(config, static_transforms)
    train_set = SimpleCachedDataset(train_set, runtime_transforms)
    test_set = SimpleCachedDataset(test_set, runtime_transforms)

    train_loader, test_loader, val_loader = get_loaders(config, train_set, test_set)
    bs_scheduler = get_batch_size_scheduler(config, train_loader)

    if not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir, exist_ok=True)
   

    model = get_model(config,num_classes=num_classes)
    if model is None:
        print("No model selected, exiting...")
        return
    model.to(device)
    model = torch.jit.script(model)
    criterion = nn.CrossEntropyLoss()

    optimizer = get_optimizer(config, model, device)

    scheduler = get_scheduler(config, optimizer)

    early_stopping = get_early_stopping(config)

    def train():
        model.train()
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            def closure():
                    optimizer.zero_grad()
                    with torch.autocast(device.type, enabled=enable_half):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                    scaler.scale(loss).backward()
                    return loss
            
            with torch.autocast(device.type, enabled=enable_half):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer,closure=closure if config.optimizer == OptimizerType.SAM else None)
            scaler.update()
            optimizer.zero_grad()

            predicted = outputs.argmax(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        return 100.0 * correct / total

    @torch.inference_mode()
    def val(loader:DataLoader):
        model.eval()
        correct = 0
        total = 0

        for inputs, targets in loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=enable_half):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            predicted = outputs.argmax(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        return 100.0 * correct / total, loss

    @torch.inference_mode()
    def inference():
        model.eval()

        labels = []

        for inputs, _ in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=enable_half):
                outputs = model(inputs)

            predicted = outputs.argmax(1).tolist()
            labels.extend(predicted)

        return labels

    best = 0.0
    epochs = list(range(config.epochs))

    # Just in order to make my prints not mess with each other
    time.sleep(5)

    with tqdm(epochs) as tbar:
        for epoch in tbar:
            train_acc = train()

            val_acc, val_loss = val(val_loader if val_loader is not None else test_loader)
            if val_acc > best:
                best = val_acc
                torch.save(model.state_dict(), os.path.join(config.output_dir, f"best_model.pth"))
                
            tbar.set_description(f"Train: {train_acc:.2f}, Val: {val_acc:.2f}, Best: {best:.2f}")

            # Early stopping mechanism
            if early_stopping[0] is True:
                if val_loss < early_stopping[2]:
                    early_stopping[2] = val_loss # Best loss
                    early_stopping[3] = early_stopping[1] # Reset to initial value
                else:
                    early_stopping[3] -= 1 # Decreasing counter
                    if early_stopping[3] == 0:
                        break

           
            if scheduler is not None:
                scheduler.step()
            
            if bs_scheduler is not None:
                bs_scheduler.step()




def main():
    test_settings = DEFAULT_CONFIG

    models = [ModelType.RESNET50]
    optimizers = [OptimizerType.MUON, OptimizerType.ADAM]
    transforms = [[TransformType.HORIZONTAL_FLIP, TransformType.VERTICAL_FLIP, TransformType.NORMALIZE],
                [TransformType.RANDOM_CROP, TransformType.GRAYSCALE, TransformType.NORMALIZE]]

    for model in models:
        for optimizer in optimizers:
            for transform in transforms:
                test_settings.model = model
                test_settings.optimizer = optimizer
                test_settings.transforms = transform
                print("========================")

                print(f"Using model {model}, optimizer {optimizer}, transform {transform}")

                test_nn(test_settings)

                print("========================")

if __name__ == "__main__":
    main()