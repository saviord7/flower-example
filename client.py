import argparse
import flwr as fl
import numpy as np
import tensorflow as tf
import logging
from pathlib import Path

from net import build_model

EPOCHS = 1

def load_data(cid: int, num_clients: int = 4):
    (x_train, y_train), _ = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    y_train = y_train.squeeze()

    idxs = np.array_split(np.arange(len(x_train)), num_clients)
    client_idxs = idxs[cid]
    return x_train[client_idxs], y_train[client_idxs]


def setup_client_logging(cid: int):
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"client_{cid}.log"

    if log_file.exists():
        log_file.unlink()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    return logger


class CifarClient(fl.client.NumPyClient):
    def __init__(self, cid: int, logger):
        self.cid = cid
        self.logger = logger
        self.model = build_model()
        self.x_train, self.y_train = load_data(cid)
        self.logger.info(f"Client {cid} loaded {len(self.x_train)} training samples")

    def get_parameters(self, config):
        self.logger.debug(f"Client {self.cid}: returning parameters")
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.logger.info(f"Client {self.cid}: starting fit round")
        self.model.set_weights(parameters)
        self.model.fit(self.x_train, self.y_train, epochs=EPOCHS, batch_size=32, verbose=0)
        loss, acc = self.model.evaluate(self.x_train, self.y_train, verbose=0)
        self.logger.info(f"Client {self.cid}: fit completed, loss={loss:.4f}, accuracy={acc:.4f}")
        return self.model.get_weights(), len(self.x_train), {"accuracy": acc}

    def evaluate(self, parameters, config):
        self.logger.info(f"Client {self.cid}: starting evaluate")
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.x_train, self.y_train, verbose=0)
        self.logger.info(f"Client {self.cid}: evaluate completed, loss={loss:.4f}, accuracy={accuracy:.4f}")
        return loss, len(self.x_train), {"accuracy": accuracy}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--client_id", type=int, required=True)
    args = parser.parse_args()

    logger = setup_client_logging(args.client_id)
    logger.info(f"Starting client {args.client_id}...")

    client = CifarClient(args.client_id, logger)
    fl.client.start_numpy_client(server_address="127.0.0.1:9090", client=client)
    logger.info(f"Client {args.client_id} finished")