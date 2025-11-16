from typing import Optional, Tuple, List, Annotated
from enum import Enum
from pydantic import BaseModel, Field, field_validator
import os

# ===== Enums =====
class RuntimeMethod(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"
    MPS = "mps"


class TransformType(str, Enum):
    HORIZONTAL_FLIP = "horizontal_flip"
    VERTICAL_FLIP = "vertical_flip"
    RANDOM_CROP = "random_crop"
    GRAYSCALE = "grayscale"
    NORMALIZE = "normalize"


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
    PRE_ACT_RESNET = "preact_resnet"
    VGG16 = "vgg16"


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
        default=ModelType.PRE_ACT_RESNET,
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

    # Early stopping
    early_stopping: bool = Field(
        default=False,
        description="Whether to use early stopping",
    )
    early_stopping_patience: Optional[int] = Field(
        default=10,
        gt=0,
        description="Number of epochs to wait before early stopping",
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

    # Batch size scheduler
    batch_size_scheduler: BatchSizeSchedulerType = Field(
        default=BatchSizeSchedulerType.NONE,
        description="Batch size scheduler to use",
        )
    max_batch_size: int = Field(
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

    output_dir: str = Field(
        default=os.path.join(os.path.curdir, "outputs"),
        description="Directory to save training outputs",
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

    # --- Pydantic v2 Config ---
    model_config = {
        "use_enum_values": False,
        "validate_assignment": True,
        "arbitrary_types_allowed": False,
    }


# ===== Default instance =====
DEFAULT_CONFIG = TrainingConfig(
    runtime_method=RuntimeMethod.AUTO,
    dataset=DatasetType.CIFAR100,
    model=ModelType.PRE_ACT_RESNET,
    optimizer=OptimizerType.SGD,
    scheduler=SchedulerType.NONE,
    early_stopping=False,
    transforms=[TransformType.NORMALIZE],
)
