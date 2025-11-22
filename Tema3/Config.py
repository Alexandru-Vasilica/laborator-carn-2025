from typing import Optional, Tuple, List
from enum import Enum
from pydantic import BaseModel, Field, field_validator
import os

class RuntimeMethod(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"
    MPS = "mps"


class TransformType(str, Enum):
    HORIZONTAL_FLIP = "horizontal_flip"
    VERTICAL_FLIP = "vertical_flip"
    GRAYSCALE = "grayscale"
    NORMALIZE = "normalize"
    CROP = "crop"
    ERASE = "erase"
    PAD = "pad"
    COLOR_JITTER = "color_jitter"
    MIXUP = "mixup"
    CUTMIX = "cutmix"
    RESIZE = "resize"


class DatasetType(str, Enum):
    MNIST = "mnist"
    CIFAR10 = "cifar10"
    CIFAR100 = "cifar100"
    OXFORD_IIIT_PETS = "oxford_iiit_pets"


class ModelType(str, Enum):
    MLP = "mlp"
    LE_NET = "lenet"
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    RESNET14D = "resnet14d"
    RESNET26D="resnet26d"
    PRE_ACT_RESNET_18 = "preact_resnet_18"
    PRE_ACT_RESNET_34 = "preact_resnet_34"
    PRE_ACT_RESNET_50 = "preact_resnet_50"
    PRE_ACT_RESNET_101 = "preact_resnet_101"
    PRE_ACT_RESNET_152 = "preact_resnet_152"
    VGG16 = "vgg16"
    WIDE_RESNET_28 = "wide_resnet_28"
    RESNET26D_CIFAR = "resnet26d_cifar"


class OptimizerType(str, Enum):
    SGD = "sgd"
    SGD_MOMENTUM = "sgd_momentum"
    SGD_WEIGHT_DECAY = "sgd_weight_decay"
    ADAM = "adam"
    ADAM_W = "adamw"
    RMS_PROP = "rmsprop"
    SAM = "sam"
    MUON = "muon"


class SchedulerType(str, Enum):
    NONE = "none"
    STEP_LR = "step_lr"
    REDUCE_LR_ON_PLATEAU = "reduce_lr_on_plateau"
    COSINE_ANNEALING = "cosine_annealing"
    COSINE_ANNEALING_WARM_RESTARTS = "cosine_annealing_warm_restarts"


class BatchSizeSchedulerType(str, Enum):
    NONE = "none"
    LINEAR = "linear"
    COSINE_ANNEALING = "cosine_annealing"
    STEP = "step"
    INCREASE_ON_PLATEAU = "increase_on_plateau"



# ===== Model =====
class TrainingConfig(BaseModel):
    """Validated training configuration for ML experiments."""

    # Runtime
    runtime_method: RuntimeMethod = Field(
        default=RuntimeMethod.GPU,
        description="Runtime method: CPU, GPU, or AUTO",
    )

    # Dataset
    dataset: DatasetType = Field(
        default=DatasetType.CIFAR100,
        description="Dataset to use for training",
    )

    # Model
    model: ModelType = Field(
        default=ModelType.RESNET26D,
        description="Model architecture to use",
    )

    # Optimizer
    optimizer: OptimizerType = Field(
        default=OptimizerType.SGD,
        description="Optimizer to use for training",
    )
    learning_rate: float = Field(
        default=0.01,
        gt=0.0,
        description="Learning rate for optimizer",
    )
    momentum: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Momentum for SGD optimizer variants",
    )
    weight_decay: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight decay (L2 regularization) coefficient",
    )
    nesterov: bool = Field(
        default=False,
        description="Whether to use Nesterov momentum (for SGD variants)",
    )

    # Scheduler
    scheduler: SchedulerType = Field(
        default=SchedulerType.NONE,
        description="Learning rate scheduler to use",
    )
    step_size: int = Field(
        default=10,
        gt=0,
        description="Step size for StepLR scheduler",
    )
    gamma: float = Field(
        default=0.1,
        gt=0.0,
        le=1.0,
        description="Gamma (decay factor) for StepLR scheduler",
    )
    cosine_t_max: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum number of iterations for CosineAnnealingLR (defaults to epochs if None)",
    )
    cosine_eta_min: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum learning rate for CosineAnnealingLR",
    )
    cosine_t_0: int = Field(
        default=10,
        gt=0,
        description="Number of iterations for the first restart in CosineAnnealingWarmRestarts",
    )
    cosine_t_mult: int = Field(
        default=2,
        gt=0,
        description="Factor to increase T_i after a restart in CosineAnnealingWarmRestarts",
    )

    # Early stopping
    early_stopping: bool = Field(
        default=False,
        description="Whether to use early stopping based on loss",
    )
    early_stopping_patience: Optional[int] = Field(
        default=10,
        gt=0,
        description="Number of epochs to wait before early stopping",
    )
    early_stopping_accuracy_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Stop training when validation accuracy reaches this threshold",
    )

    # Data loading
    batch_size_train: int = Field(
        default=64,
        gt=0,
        description="Batch size for training",
    )
    batch_size_test: int = Field(
        default=500,
        gt=0,
        description="Batch size for testing",
    )
    shuffle: bool = Field(
        default=True,
        description="Whether to shuffle training data",
    )
    pin_memory: bool = Field(
        default=True,
        description="Whether to pin memory in data loaders",
    )
    dataloader_num_workers: int = Field(
        default=2,
        ge=0,
        description="Number of worker threads for data loading",
    )
    validation_split: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Validation split percentage",
    )

    # Data transforms
    transforms: List[TransformType] = Field(
        default_factory=lambda: [TransformType.NORMALIZE],
        description="List of transforms to apply to data",
    )
    resize_size: int = Field(
        default=32,
        gt=0,
        description="Size for Resize transform",
    )
    resize_crop_size: int = Field(
        default=32,
        gt=0,
        description="Size for RandomResizedCrop transform",
    )
    normalize_mean: Tuple[float, float, float] = Field(
        default=(0.485, 0.456, 0.406),
        description="Mean values for normalization (RGB channels)",
    )
    normalize_std: Tuple[float, float, float] = Field(
        default=(0.229, 0.224, 0.225),
        description="Standard deviation values for normalization (RGB channels)",
    )
    mixup_alpha: float = Field(
        default=1.0,
        gt=0.0,
        description="Alpha parameter for MixUp augmentation (higher = more mixing)",
    )
    cutmix_alpha: float = Field(
        default=1.0,
        gt=0.0,
        description="Alpha parameter for CutMix augmentation (higher = more mixing)",
    )

    # Batch size scheduler
    batch_size_scheduler: BatchSizeSchedulerType = Field(
        default=BatchSizeSchedulerType.NONE,
        description="Batch size scheduler to use",
        )
    min_batch_size: int = Field(
        default=32,
        gt=0,
        description="Minimum batch size",
        )
    max_batch_size: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum batch size",
    )
    bs_gamma: float = Field(
        default=2.0,
        gt=0.0,
        description="Gamma for batch size scheduler(StepBS)",
    )
    bs_step_size: int = Field(
        default=10,
        gt=0,
        description="Step size for batch size scheduler(StepBS)",
    )
    bs_total_iters: int = Field(
        default=10,
        gt=0,
        description="Total iterations for batch size scheduler(CosineAnnealingBS)",
    )
   
   

    # Training
    epochs: Optional[int] = Field(
        default=None,
        gt=0,
        description="Number of training epochs",
    )
    
    # Label smoothing
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Label smoothing factor (0.0 = no smoothing, 0.1 is common)",
    )
    
    # Drop path / Stochastic depth
    drop_path_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Drop path rate for stochastic depth (for timm models)",
    )
    
    # Test-Time Augmentation
    use_tta: bool = Field(
        default=False,
        description="Whether to use Test-Time Augmentation for final test evaluation",
    )
    tta_num_augmentations: int = Field(
        default=5,
        gt=0,
        description="Number of augmented versions to generate per test image for TTA",
    )

    output_dir: str = Field(
        default=os.path.join(os.path.curdir, "outputs"),
        description="Directory to save training outputs",
    )

    # Wandb
    use_wandb: bool = Field(
        default=False,
        description="Whether to use Weights & Biases for logging",
    )
    wandb_log_frequency: int = Field(
        default=1,
        gt=0,
        description="Log metrics every N epochs",
    )
    wandb_project: Optional[str] = Field(
        default=None,
        description="Wandb project name",
    )

    # --- Validators ---
    @field_validator("normalize_mean", "normalize_std")
    @classmethod
    def validate_normalization_values(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if len(v) != 3:
            raise ValueError("Normalization values must be a tuple of 3 floats (RGB channels)")
        return v

    @field_validator("transforms")
    @classmethod
    def validate_transforms(cls, v: List[TransformType]) -> List[TransformType]:
        if not isinstance(v, list):
            raise ValueError("Transforms must be a list")
        return v

    # --- Helper methods ---
    def get_device(self) -> str:
        """Return 'cuda' or 'cpu' depending on runtime_method."""
        return "cuda" if self.runtime_method == RuntimeMethod.GPU else "cpu"

    def to_dict(self) -> dict:
        """Convert config to dictionary with Enum values as strings."""
        data = self.model_dump()
        for key, value in data.items():
            if isinstance(value, Enum):
                data[key] = value.value
            elif isinstance(value, list):
                data[key] = [v.value if isinstance(v, Enum) else v for v in value]
        return data

    def __str__(self) -> str:
        """String representation of the configuration."""
        lines = [
            "="*70,
            "Training Configuration",
            "="*70,
            f"Dataset:           {self.dataset.value}",
            f"Model:             {self.model.value}",
            f"Optimizer:         {self.optimizer.value}",
            f"Learning Rate:     {self.learning_rate}",
            f"Batch Size:        {self.batch_size_train}",
            f"Epochs:            {self.epochs}",
            f"Validation Split:  {self.validation_split}",
            f"Early Stopping:    {self.early_stopping}",
            f"Scheduler:         {self.scheduler.value}",
            f"Wandb Logging:     {self.use_wandb}",
            f"Test-Time Augmentation: {self.use_tta}",
            f"Number of Augmentations: {self.tta_num_augmentations}",
        ]
        if self.use_wandb:
            lines.append(f"Wandb Project:     {self.wandb_project}")
        lines.extend([
            f"Output Directory:  {self.output_dir}",
            "="*70
        ])
        return "\n".join(lines)

  
    model_config = {
        "use_enum_values": False,
        "validate_assignment": True,
        "arbitrary_types_allowed": False,
    }



DEFAULT_CONFIG = TrainingConfig(
    runtime_method=RuntimeMethod.AUTO,
    dataset=DatasetType.CIFAR100,
    model=ModelType.RESNET26D,
    optimizer=OptimizerType.SGD,
    scheduler=SchedulerType.NONE,
    early_stopping=False,
    transforms=[TransformType.CROP, TransformType.HORIZONTAL_FLIP, TransformType.ERASE, TransformType.NORMALIZE],
)
