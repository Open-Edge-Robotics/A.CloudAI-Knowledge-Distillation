from dataclasses import dataclass
import json
import os

DEFAULT_HOST_SERVER_PORT = 5000
DEFAULT_HOST_SERVER_IP = '0.0.0.0'

DEFAULT_CLIENT_SERVER_PORT = 5000
DEFAULT_CLIENT_SERVER_IP = '192.168.55.100'  # PC A의 USB IP

@dataclass
class ServerConfig:
    """Configuration for running the edge-device distillation server."""

    edge_model_config: str = 'configs/dinov3/rein-dinov3-l_80k_4xb2_ade20k-512x512.py'
    """Path to the edge_model_config"""

    edge_model_path: str = 'weight/dinov3large/rein_merged_ade_iter_80000.pth'
    """Path to the edge_model_checkpoint"""

    device_model_config: str = 'configs/segformer/segformer_mit-b1_4xb1-160k_ade20k-512x512.py'
    """Path to the device_model_config"""

    device_model_path: str = 'weight/segformer/segformer-b1_ade20k_iter_160000.pth'
    """Path to the device_model_checkpoint"""

    # distillation setting
    kd_framework: str = 'base'

    # Server configs
    port: int = DEFAULT_HOST_SERVER_PORT
    """Port number for the server"""

    ip: str = DEFAULT_HOST_SERVER_IP
    """IP for the server"""

    # Checkpoint and Image Folder Option
    checkpoint_path: str = './edge/checkpoint'
    """Folder path for saving checkpoint"""

    image_folder_path: str = './edge/images'
    """Folder path for recieved images"""


@dataclass
class ClientConfig:
    """Configuration for running the edge-device distillation client."""
    device_model_config: str = ''
    """Path to the device_model_config"""

    device_model_path: str = ''
    """Path to the device_model_checkpoint"""

    # Server configs
    ip: str = DEFAULT_HOST_SERVER_IP
    """Host address for the server"""

    port: int = DEFAULT_HOST_SERVER_PORT
    """Port number for the server"""

    timeout_ms: int = 15000
