from common.server_client import Client
from common.config import ClientConfig
import tyro

import time
import cv2

def main(config):
    client = Client(config)
    if not client.ping(): # Verify connection
        raise RuntimeError("Cannot connect to server!")
    else:
        print('Connected to Server')

    for i in range(100):
        img = cv2.imread('edge/images/00000.png')
        img = cv2.resize(img, [1920, 1080])

        send = client.send_image(img)
        print(send, img.shape)
        weight = client.receive_weight()

if __name__ == '__main__':
    config = tyro.cli(ClientConfig)
    main(config)