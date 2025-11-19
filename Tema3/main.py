
import argparse
import json
import sys
from pathlib import Path
from typing import Optional

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from Config import TrainingConfig, DEFAULT_CONFIG
from GenericNN import test_nn


def load_json_config(config_path: str) -> TrainingConfig:
    """Load configuration from JSON file."""
    print(f"Loading JSON config from: {config_path}")
    
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    
    return TrainingConfig(**config_dict)


def load_config(config_path: Optional[str] = None) -> TrainingConfig:
    """Load configuration from file or use default."""
    if config_path is None:
        if Path("config.json").exists():
            print("Found config.json, loading...")
            return load_json_config("config.json")
        else:
            print("No config file specified, using default configuration")
            return DEFAULT_CONFIG
    
    return load_json_config(config_path)


def load_sweep_config(config_path: str) -> dict:
    """Load sweep configuration from JSON or YAML file."""
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Sweep config file not found: {config_path}")
    
    ext = Path(config_path).suffix.lower()
    
    if ext == '.json':
        with open(config_path, 'r') as f:
            return json.load(f)
    elif ext in ['.yaml', '.yml']:
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required for YAML files. Install with: pip install pyyaml")
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Use .json, .yaml, or .yml")


def train_with_config(config: TrainingConfig):
    """Run training with the given configuration."""
    print(f"\n{config}\n")
    test_nn(config)
    print(f"\nTraining completed! Model saved to: {config.output_dir}/best_model.pth\n")


def train_sweep_run():
    """Training function for a single sweep run. Called by wandb.agent()."""
    if not WANDB_AVAILABLE:
        raise ImportError("wandb is required for sweeps. Install with: pip install wandb")

    with wandb.init() as run:
    
        config_dict = dict(run.config)
        config_dict['use_wandb'] = True  
        
        config = TrainingConfig(**config_dict)
        
        test_nn(config)


def run_sweep(sweep_config_path: Optional[str], project: str, count: int, sweep_id: Optional[str] = None):
    """Initialize and run a wandb sweep, or resume an existing one."""
    if not WANDB_AVAILABLE:
        raise ImportError("wandb is required for sweeps. Install with: pip install wandb")
    
    if sweep_id:
    
        print("\n" + "="*70)
        print("Resuming Existing Wandb Sweep")
        print("="*70)
        print(f"Sweep ID:    {sweep_id}")
        print(f"Project:     {project}")
        print(f"Runs:        {count}")
        print("="*70 + "\n")
        
        print(f"Resuming sweep agent...\n")
    else:
      
        if not sweep_config_path:
            raise ValueError("Either --sweep-id or --sweep config file must be provided")
        
        # Load sweep configuration
        print(f"Loading sweep config from: {sweep_config_path}")
        sweep_config = load_sweep_config(sweep_config_path)
        
        print("\n" + "="*70)
        print("Initializing Wandb Sweep")
        print("="*70)
        print(f"Config file: {sweep_config_path}")
        print(f"Project:     {project}")
        print(f"Runs:        {count}")
        print(f"Method:      {sweep_config.get('method', 'random')}")
        metric = sweep_config.get('metric', {})
        print(f"Metric:      {metric.get('name', 'N/A')} ({metric.get('goal', 'N/A')})")
        print("="*70 + "\n")
        
        # Initialize sweep
        sweep_id = wandb.sweep(sweep_config, project=project)
        
        print(f"Sweep ID: {sweep_id}")
        print(f"Starting sweep agent...\n")
    
    # Run sweep agent
    try:
        wandb.agent(sweep_id, function=train_sweep_run, count=count, project=project)
        
        print("\n" + "="*70)
        print("Sweep Completed!")
        print(f"View results at: https://wandb.ai/{project}/sweeps/{sweep_id}")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n\nSweep interrupted by user")
        print(f"Resume with: python main.py --sweep-id {sweep_id} --project {project}")
        raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Neural Network Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with JSON config
  python main.py --config config.json

  # Run a new sweep
  python main.py --sweep sweep.yaml --project my-project --count 5
  
  # Resume an existing sweep
  python main.py --sweep-id abc123def --project my-project --count 10
        """
    )
    
    # Training config options
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to training configuration JSON file'
    )
    
    # Sweep options
    parser.add_argument(
        '--sweep',
        type=str,
        default=None,
        help='Path to sweep configuration file (YAML or JSON)'
    )
    parser.add_argument(
        '--sweep-id',
        type=str,
        default=None,
        help='Existing sweep ID to resume (e.g., abc123def)'
    )
    parser.add_argument(
        '--project',
        type=str,
        default='rn-sweep',
        help='Wandb project name for sweeps (default: rn-sweep)'
    )
    parser.add_argument(
        '--count',
        type=int,
        default=5,
        help='Number of sweep runs to execute (default: 5)'
    )
    
    args = parser.parse_args()
    
 
    if args.sweep or args.sweep_id:
       
        try:
            run_sweep(args.sweep, args.project, args.count, args.sweep_id)
            return 0
        except KeyboardInterrupt:
            print("\n\nSweep interrupted by user")
            return 0
        except Exception as e:
            print(f"Error during sweep: {e}")
            import traceback
            traceback.print_exc()
            return 1
    else:
      
        try:
            config = load_config(args.config)
            train_with_config(config)
            return 0
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            return 0
        except Exception as e:
            print(f"Error during training: {e}")
            import traceback
            traceback.print_exc()
            return 1


if __name__ == "__main__":
    sys.exit(main())
