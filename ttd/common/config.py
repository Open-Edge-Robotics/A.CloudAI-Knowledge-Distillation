from dataclasses import dataclass
import json
import os

DEFAULT_HOST_SERVER_PORT = 5555
DEFAULT_HOST_SERVER_IP = '172.27.183.243'

DEFAULT_CLIENT_SERVER_PORT = 5555
DEFAULT_CLIENT_SERVER_IP = '172.27.183.242'


@dataclass
class ServerConfig:
    """Configuration for running the edge-device distillation server."""

    edge_model_config: str = 'configs/dinov3/rein-dinov3-l_mask2former_4xb2_citys2acdc-1024x1024.py'
    """Path to the edge_model_config"""

    edge_model_path: str = 'weight/dinov3large/rein_merged_iter_40000.pth'
    """Path to the edge_model_checkpoint"""

    device_model_config: str = 'configs/segformer/segformer_mit-b1_8xb1-160k_citys2acdc-1024x1024.py'
    """Path to the device_model_config"""

    device_model_path: str = 'segformer_mit-b1_8x1_1024x1024_160k_cityscapes_20211208_064213-655c7b3f.pth'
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
    device_model_config: str = 'configs/segformer/segformer_mit-b1_8xb1-160k_citys2acdc-1024x1024.py'
    """Path to the device_model_config"""

    device_model_path: str = 'segformer_mit-b1_8x1_1024x1024_160k_cityscapes_20211208_064213-655c7b3f.pth'
    """Path to the device_model_checkpoint"""

    # Server configs
    ip: str = DEFAULT_HOST_SERVER_IP
    """Host address for the server"""

    port: int = DEFAULT_HOST_SERVER_PORT
    """Port number for the server"""

    timeout_ms: int = 15000
