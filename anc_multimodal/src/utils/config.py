import copy
import yaml


def load_config(path: str) -> dict:
    """Load a YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def merge_configs(base: dict, override: dict) -> dict:
    """Deep-merge override into base config. Override values take precedence."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config_with_defaults(path: str, defaults_path: str = None) -> dict:
    """Load config, optionally merging on top of a defaults file."""
    config = load_config(path)
    if defaults_path:
        defaults = load_config(defaults_path)
        config = merge_configs(defaults, config)
    return config
