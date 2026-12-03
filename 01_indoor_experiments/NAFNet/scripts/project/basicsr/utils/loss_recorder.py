import csv
import json
import math
import os
from datetime import datetime


class LossRecorderEarlyStopping:
    """Write iteration/epoch losses to CSV and stop on an epoch-loss plateau."""

    def __init__(self, experiment_dir, options, logger, tb_logger=None, rank=0):
        self.options = options or {}
        self.logger = logger
        self.tb_logger = tb_logger
        self.rank = rank
        self.enabled = bool(self.options.get('enabled', False))
        self.monitor = self.options.get('monitor', 'l_pix')
        self.mode = self.options.get('mode', 'min')
        self.min_epochs = int(self.options.get('min_epochs', 0))
        self.patience = int(self.options.get('patience', 20))
        self.min_delta = float(self.options.get('min_delta', 0.0))
        self.ema_alpha = float(self.options.get('ema_alpha', 0.2))

        if self.mode not in ('min', 'max'):
            raise ValueError("early_stopping.mode must be 'min' or 'max'.")
        if self.patience < 1:
            raise ValueError('early_stopping.patience must be at least 1.')
        if not 0 < self.ema_alpha <= 1:
            raise ValueError('early_stopping.ema_alpha must be in (0, 1].')

        self.iteration_csv = os.path.join(experiment_dir, 'loss_history.csv')
        self.epoch_csv = os.path.join(experiment_dir, 'epoch_loss.csv')
        self.state_path = os.path.join(experiment_dir, 'early_stopping_state.json')
        self.epoch_sum = 0.0
        self.epoch_count = 0
        self.ema = None
        self.best = None
        self.bad_epochs = 0

        if self.rank == 0:
            os.makedirs(experiment_dir, exist_ok=True)
            self._ensure_csv(
                self.iteration_csv,
                ['time', 'epoch', 'iteration', 'l_pix', 'l_l1',
                 'monitored_loss', 'learning_rate'])
            self._ensure_csv(
                self.epoch_csv,
                ['epoch', 'last_iteration', 'monitor', 'mean_loss',
                 'ema_loss', 'best_ema_loss', 'bad_epochs'])
            self._load_state()
            self.logger.info(
                f'Loss CSV recorder enabled: {self.iteration_csv}')
            if self.enabled:
                self.logger.info(
                    'Early stopping enabled: '
                    f'monitor={self.monitor}, mode={self.mode}, '
                    f'min_epochs={self.min_epochs}, patience={self.patience}, '
                    f'min_delta={self.min_delta}, ema_alpha={self.ema_alpha}.')

    @staticmethod
    def _ensure_csv(path, header):
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, 'w', newline='', encoding='utf-8') as file:
                csv.writer(file).writerow(header)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, 'r', encoding='utf-8') as file:
                state = json.load(file)
            self.ema = state.get('ema')
            self.best = state.get('best')
            self.bad_epochs = int(state.get('bad_epochs', 0))
            self.logger.info(
                f'Restored early-stopping state: best={self.best}, '
                f'bad_epochs={self.bad_epochs}.')
        except (OSError, ValueError, TypeError) as error:
            self.logger.warning(
                f'Could not restore early-stopping state: {error}')

    def _save_state(self, epoch, iteration):
        if self.rank != 0:
            return
        state = {
            'epoch': epoch,
            'iteration': iteration,
            'ema': self.ema,
            'best': self.best,
            'bad_epochs': self.bad_epochs,
        }
        with open(self.state_path, 'w', encoding='utf-8') as file:
            json.dump(state, file, ensure_ascii=False, indent=2)

    def update(self, epoch, iteration, losses, learning_rate):
        if self.monitor not in losses:
            raise KeyError(
                f'Early-stopping monitor {self.monitor!r} is not present in '
                f'model losses: {list(losses.keys())}')

        numeric_losses = {name: float(value) for name, value in losses.items()}
        loss = numeric_losses[self.monitor]
        if not all(math.isfinite(value) for value in numeric_losses.values()):
            raise FloatingPointError(
                f'Non-finite loss at iteration {iteration}: {numeric_losses}')

        self.epoch_sum += loss
        self.epoch_count += 1

        if self.rank == 0:
            with open(self.iteration_csv, 'a', newline='', encoding='utf-8') as file:
                csv.writer(file).writerow([
                    datetime.now().isoformat(timespec='seconds'),
                    epoch,
                    iteration,
                    f'{numeric_losses.get("l_pix", float("nan")):.10g}',
                    f'{numeric_losses.get("l_l1", float("nan")):.10g}',
                    f'{loss:.10g}',
                    f'{float(learning_rate):.10g}',
                ])

    def finish_epoch(self, epoch, iteration):
        """Return True when the smoothed epoch loss has stopped improving."""
        if self.epoch_count == 0:
            return False

        mean_loss = self.epoch_sum / self.epoch_count
        self.epoch_sum = 0.0
        self.epoch_count = 0

        if self.ema is None:
            self.ema = mean_loss
        else:
            self.ema = (self.ema_alpha * mean_loss +
                        (1.0 - self.ema_alpha) * self.ema)

        if self.best is None:
            improved = True
        elif self.mode == 'min':
            improved = self.ema < self.best - self.min_delta
        else:
            improved = self.ema > self.best + self.min_delta

        if improved:
            self.best = self.ema
            self.bad_epochs = 0
        elif epoch >= self.min_epochs:
            self.bad_epochs += 1

        if self.rank == 0:
            with open(self.epoch_csv, 'a', newline='', encoding='utf-8') as file:
                csv.writer(file).writerow([
                    epoch,
                    iteration,
                    self.monitor,
                    f'{mean_loss:.10g}',
                    f'{self.ema:.10g}',
                    f'{self.best:.10g}',
                    self.bad_epochs,
                ])
            self._save_state(epoch, iteration)
            if self.tb_logger is not None:
                self.tb_logger.add_scalar(
                    f'epoch_losses/{self.monitor}', mean_loss, epoch)
                self.tb_logger.add_scalar(
                    f'epoch_losses/{self.monitor}_ema', self.ema, epoch)
            self.logger.info(
                f'Epoch {epoch} loss: mean={mean_loss:.6f}, '
                f'ema={self.ema:.6f}, best={self.best:.6f}, '
                f'bad_epochs={self.bad_epochs}/{self.patience}.')

        return (self.enabled and epoch >= self.min_epochs and
                self.bad_epochs >= self.patience)
