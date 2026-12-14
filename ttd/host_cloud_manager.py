from common import Server, ServerConfig
import tyro
import logging
import sys
import os


def setup_logging(log_file="server.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )


def main(config):
    server = Server(config)
    
    log_file = os.path.join(config.checkpoint_path, "server.log")
    setup_logging(log_file)
    
    server.run()


if __name__ == '__main__':
    config = tyro.cli(ServerConfig)
    main(config)
