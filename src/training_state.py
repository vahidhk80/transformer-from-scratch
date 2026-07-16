import csv
from enum import Enum
from dataclasses import dataclass

class StopReason(Enum):
    RUNNING = "running"
    EARLY_STOPPING = "early_stopping"
    MAX_EPOCHS = "max_epochs"
    INTERRUPTED = "interrupted"
    
@dataclass
class TrainingUpdateResult:
    save_best: bool = False
    should_stop: bool = False


class TrainingHistory:
    def __init__(self,
        epochs = None,
        train_losses = None,
        train_accuracies = None,
        test_losses = None,
        test_accuracies = None,
    ):
        self._epochs = epochs if epochs is not None else []
        self._train_losses = train_losses if train_losses is not None else []
        self._train_accuracies = train_accuracies if train_accuracies is not None else []
        self._test_losses = test_losses if test_losses is not None else []
        self._test_accuracies = test_accuracies if test_accuracies is not None else []

    @property
    def epochs(self):
        return self._epochs
    
    @property
    def train_loss(self):
        return self._train_losses
    
    @property
    def train_acc(self):
        return self._train_accuracies

    @property
    def test_loss(self):
        return self._test_losses
    
    @property
    def test_acc(self):
        return self._test_accuracies
    
    def update(self, epoch, train_loss, train_acc, test_loss, test_acc):
        self._epochs.append(epoch)
        self._train_losses.append(train_loss)
        self._train_accuracies.append(train_acc)
        self._test_losses.append(test_loss)
        self._test_accuracies.append(test_acc)

    def to_dict(self):
        return {
            "epochs": self._epochs,
            "train_losses": self._train_losses,
            "train_accuracies": self._train_accuracies,
            "test_losses": self._test_losses,
            "test_accuracies": self._test_accuracies
        }

    @classmethod
    def from_dict(cls, data):
        history = cls(
            epochs=data["epochs"],
            train_losses=data["train_losses"],
            train_accuracies=data["train_accuracies"],
            test_losses=data["test_losses"],
            test_accuracies=data["test_accuracies"]
        )
        return history
    def save_csv(self, file_path):
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, mode="w", newline="") as file:
            writer = csv.writer(file)

            writer.writerow([
                "epoch",
                "train_loss",
                "train_acc",
                "test_loss",
                "test_acc",
            ])

            writer.writerows(
                zip(
                    self._epochs,
                    self._train_losses,
                    self._train_accuracies,
                    self._test_losses,
                    self._test_accuracies,
                )
            )

class EarlyStopping:
    def __init__(self, patience):
        if patience <= 0:
            raise ValueError("Patience must be a positive integer. ")
        self._patience = patience
        self._counter = 0

    @property
    def patience(self):
        return self._patience
    
    @property
    def counter(self):
        return self._counter

    def update(self, improved):
        if improved:
            self._counter = 0
        else:
            self._counter += 1
        return self._counter >= self._patience
    
    def reset(self):
        self._counter = 0

    def to_dict(self):
        return {
            "patience": self._patience,
            "counter": self._counter,
        }
    
    @classmethod
    def from_dict(cls, data):
        early_stopping = cls(
            patience=data["patience"]
        )
        early_stopping._counter = data["counter"]
        return early_stopping

class TrainingState:
    def __init__(
        self,
        epoch=0,
        best_accuracy=float("-inf"),
        history=None,
        early_stopping=None,
        stop_reason=StopReason.RUNNING,
    ):
        self._epoch = epoch
        self._best_accuracy = best_accuracy
        self._history = (
            history
            if history is not None
            else TrainingHistory()
        )

        self._early_stopping = (
            early_stopping
            if early_stopping is not None
            else EarlyStopping(patience=5)
        )
        self._stop_reason = stop_reason

    @property
    def epoch(self):
        return self._epoch

    @property
    def best_accuracy(self):
        return self._best_accuracy

    @property
    def history(self):
        return self._history

    @property
    def early_stopping(self):
        return self._early_stopping
    
    @property
    def stop_reason(self):
        return self._stop_reason
    
    def update(
        self,
        epoch,
        train_loss,
        train_acc,
        test_loss,
        test_acc,
    ):
        self._epoch = epoch

        self._history.update(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_loss=test_loss,
            test_acc=test_acc,
        )

        improved = self._update_best_accuracy(test_acc)
        should_stop = self._early_stopping.update(improved)

        if should_stop:
            self._stop_reason = StopReason.EARLY_STOPPING
        else:
            self._stop_reason = StopReason.RUNNING
        
        return TrainingUpdateResult(
            save_best=improved,
            should_stop=should_stop,
        )
    
    def mark_max_epochs_reached(self):
        self._stop_reason = StopReason.MAX_EPOCHS
    
    def mark_interrupted(self):
        self._stop_reason = StopReason.INTERRUPTED

    def reset_early_stopping(self):
        self._early_stopping.reset()
        self._stop_reason = StopReason.RUNNING
    
    def _update_best_accuracy(self, test_accuracy):
        if test_accuracy > self._best_accuracy:
            self._best_accuracy = test_accuracy
            return True

        return False

    def to_dict(self):
        return {
            "epoch": self._epoch,
            "best_accuracy": self._best_accuracy,
            "history": self._history.to_dict(),
            "early_stopping": self._early_stopping.to_dict(),
            "stop_reason": self._stop_reason.value,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            epoch=data["epoch"],
            best_accuracy=data["best_accuracy"],
            history=TrainingHistory.from_dict(data["history"]),
            early_stopping=EarlyStopping.from_dict(data["early_stopping"]),
            stop_reason=StopReason(data["stop_reason"]),
        )




    
