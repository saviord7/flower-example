from typing import Dict, Optional, Tuple
import flwr as fl
import tensorflow as tf
import logging
from pathlib import Path
import matplotlib.pyplot as plt

from net import build_model

ROUNDS_NUMBER = 5

log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
log_file = log_dir / "server.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

loss_centralized = []
accuracy_centralized = []


def get_evaluate_fn():
    (x_test, y_test) = tf.keras.datasets.cifar10.load_data()[1]
    x_test = x_test.astype("float32") / 255.0
    y_test = y_test.squeeze()

    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    def evaluate(server_round: int, parameters, config) -> Optional[Tuple[float, Dict[str, fl.common.Scalar]]]:
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        
        if server_round == 0:
            loss_centralized.append((0, loss))
            accuracy_centralized.append((0, accuracy))
        else:
            loss_centralized.append((server_round, loss))
            accuracy_centralized.append((server_round, accuracy))
        
        logger.info(f"Server round {server_round}: loss={loss:.4f}, accuracy={accuracy:.4f}")
        return loss, {"accuracy": accuracy}

    return evaluate


def save_plot():
    rounds_loss = [x[0] for x in loss_centralized]
    loss_values = [x[1] for x in loss_centralized]
    
    rounds_acc = [x[0] for x in accuracy_centralized]
    acc_values = [x[1] for x in accuracy_centralized]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.plot(rounds_loss, loss_values, 'r-', marker='s', label='Loss (centralized)')
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Loss', color='r', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='r')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()
    ax2.plot(rounds_acc, [x * 100 for x in acc_values], 'g-', marker='o', label='Accuracy (%)')
    ax2.set_ylabel('Accuracy (%)', color='g', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.legend(loc='upper right')
    
    fig.suptitle('Federated Learning - CIFAR-10', fontsize=14, fontweight='bold')
    
    fig.tight_layout()
    
    plot_path = log_dir / "loss_accuracy.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Plot saved to {plot_path}")


def main() -> None:
    logger.info("Starting Flower server...")
    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        evaluate_fn=get_evaluate_fn(),
        initial_parameters=fl.common.ndarrays_to_parameters(model.get_weights()),
    )

    logger.info("Starting server at 0.0.0.0:9090 for ${ROUNDS_NUMBER} rounds")
    fl.server.start_server(
        server_address="0.0.0.0:9090",
        config=fl.server.ServerConfig(num_rounds=ROUNDS_NUMBER),
        strategy=strategy,
    )
    logger.info("Server finished all rounds")
    
    logger.info("Saving loss/accuracy plot...")
    save_plot()


if __name__ == "__main__":
    logger.info("Starting server...")
    main()