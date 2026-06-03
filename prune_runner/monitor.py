from __future__ import annotations

import atexit
import signal
from pathlib import Path
from typing import Any, Callable

from prune_runner.config import ExperimentConfig
from prune_runner.eval.helpers import eval_top1
from prune_runner.results.writer import flush_results, resolve_results_path

# Global step for finetune epoch scalars: round_idx * STRIDE + epoch (keeps rounds separated on x-axis)
TB_EPOCH_STRIDE = 10_000


def trajectory_step(cumulative_ratio: float, round_idx: int) -> int:
    """Shared x-axis for prune-milestone scalars (one curve per metric across rounds)."""
    return int(round(float(cumulative_ratio) * 1000)) + int(round_idx)


def finetune_epoch_step(round_idx: int, epoch: int) -> int:
    return int(round_idx) * TB_EPOCH_STRIDE + int(epoch)


def _mean_per_class_drop(drop_map: dict[str, float] | None) -> float | None:
    if not drop_map:
        return None
    vals = [float(v) for v in drop_map.values()]
    return sum(vals) / len(vals) if vals else None


def _max_per_class_drop(drop_map: dict[str, float] | None) -> float | None:
    if not drop_map:
        return None
    vals = [float(v) for v in drop_map.values()]
    return max(vals) if vals else None


class ExperimentMonitor:
    """
    Incremental results JSON + TensorBoard scalars during ``run_experiment``.

    Milestone metrics (eval / model after prune or finetune) use **one tag per metric** and
    ``trajectory_step`` as the global step so TensorBoard draws a single curve across rounds.

    Per-epoch train metrics use ``finetune/*`` (or ``pre_adapt/*``) with ``finetune_epoch_step``.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        *,
        results_dir: Path,
        project_root: Path,
    ) -> None:
        output = cfg.section("output")
        self._results: dict[str, Any] | None = None
        self._results_path: Path | None = None
        self._stem = cfg.stem

        self.live_enabled = bool(output.get("live_results", True))
        self.flush_each_epoch = bool(output.get("flush_each_epoch", True))
        if self.live_enabled:
            explicit = output.get("results_path")
            overwrite = bool(output.get("overwrite_results", True))
            self._results_path = resolve_results_path(
                results_dir,
                cfg.stem,
                explicit=explicit,
                overwrite=overwrite,
            )

        tb_cfg = output.get("tensorboard") or {}
        if isinstance(tb_cfg, bool):
            tb_cfg = {"enabled": tb_cfg}
        self.tb_enabled = bool(tb_cfg.get("enabled", True))
        self.tb_each_epoch = bool(tb_cfg.get("flush_each_epoch", True))
        self._writer = None
        self._tb_log_dir: Path | None = None

        if self.tb_enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise ImportError(
                    "TensorBoard logging requires tensorboard. Install with: pip install tensorboard"
                ) from exc
            log_dir = tb_cfg.get("log_dir")
            if log_dir:
                base = Path(log_dir).expanduser()
                if not base.is_absolute():
                    base = project_root / base
                self._tb_log_dir = base / cfg.stem
            else:
                self._tb_log_dir = project_root / "runs" / cfg.stem
            self._tb_log_dir.mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=str(self._tb_log_dir))
            print(f"TensorBoard log dir: {self._tb_log_dir}")
            atexit.register(self.close)

    def bind_results(self, results: dict[str, Any]) -> None:
        self._results = results
        if self.live_enabled and self._results_path:
            self.flush("start")

    def results_path(self) -> Path | None:
        return self._results_path

    def tensorboard_log_dir(self) -> Path | None:
        return self._tb_log_dir

    def flush(self, checkpoint: str) -> None:
        if not self.live_enabled or self._results is None or self._results_path is None:
            return
        status = "running"
        flush_results(self._results_path, self._results, status=status, checkpoint=checkpoint)
        print(f"Results checkpoint [{checkpoint}] -> {self._results_path}")

    def finalize(self) -> Path | None:
        if self._results is None:
            self.close()
            return self._results_path
        if self.live_enabled and self._results_path:
            flush_results(
                self._results_path,
                self._results,
                status="complete",
                checkpoint="complete",
            )
            print(f"Results complete -> {self._results_path}")
        self.close()
        return self._results_path

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None

    def install_interrupt_handler(self) -> None:
        """Flush partial results on Ctrl+C."""

        def _handler(signum, frame):
            if self._results is not None and self._results_path is not None:
                flush_results(
                    self._results_path,
                    self._results,
                    status="interrupted",
                    checkpoint="interrupted",
                )
                print(f"\nInterrupted — partial results saved to {self._results_path}")
            self.close()
            raise KeyboardInterrupt

        try:
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            pass

    def _tb_scalar(self, tag: str, value: float | None, step: int, *, flush: bool = False) -> None:
        if self._writer is None or value is None:
            return
        self._writer.add_scalar(tag, float(value), step)
        if flush:
            self._writer.flush()

    def log_eval(
        self,
        stage: str,
        metrics: dict[str, Any],
        *,
        step: int,
        extra_scalars: dict[str, float | None] | None = None,
    ) -> None:
        """``stage`` e.g. ``before_prune``, ``after_prune``, ``after_finetune`` → one curve per tag."""
        top1 = eval_top1(metrics)
        self._tb_scalar(f"eval/{stage}/top1", top1, step)
        if "val_loss" in metrics:
            self._tb_scalar(f"eval/{stage}/val_loss", float(metrics["val_loss"]), step)
        if extra_scalars:
            for name, val in extra_scalars.items():
                self._tb_scalar(f"eval/{stage}/{name}", val, step)

    def log_round_eval(
        self,
        round_idx: int,
        cumulative_ratio: float,
        *,
        stage: str,
        metrics: dict[str, Any],
        top1_drop: float | None = None,
        per_class_drop: dict[str, float] | None = None,
    ) -> None:
        step = trajectory_step(cumulative_ratio, round_idx)
        self.log_eval(
            stage,
            metrics,
            step=step,
            extra_scalars={"top1_drop": top1_drop},
        )
        mean_d = _mean_per_class_drop(per_class_drop)
        max_d = _max_per_class_drop(per_class_drop)
        self._tb_scalar(f"eval/{stage}/per_class_drop_mean", mean_d, step)
        self._tb_scalar(f"eval/{stage}/per_class_drop_max", max_d, step)
        if self._writer is not None:
            self._writer.flush()

    def log_model_stats(
        self,
        stage: str,
        *,
        params: int | None,
        flops: float | None,
        param_fraction_removed: float | None,
        step: int,
    ) -> None:
        """``stage`` e.g. ``before_prune``, ``after_prune``, ``after_finetune`` — same tag every round."""
        self._tb_scalar(f"model/{stage}/params", float(params) if params is not None else None, step)
        self._tb_scalar(f"model/{stage}/flops", flops, step)
        self._tb_scalar(f"model/{stage}/param_fraction_removed", param_fraction_removed, step)
        if self._writer is not None:
            self._writer.flush()

    def make_train_epoch_callback(
        self,
        *,
        section: str,
        round_idx: int | None,
        on_flush: Callable[[], None] | None = None,
    ) -> Callable[[dict[str, Any]], None]:
        """Per-epoch scalars under ``{section}/train_loss`` etc. (one chart per metric)."""

        def _on_epoch(record: dict[str, Any]) -> None:
            epoch = int(record.get("epoch", 0))
            if self.tb_enabled and self.tb_each_epoch:
                if round_idx is None:
                    step = epoch
                else:
                    step = finetune_epoch_step(round_idx, epoch)
                prefix = section
                self._tb_scalar(f"{prefix}/train_loss", record.get("train_loss"), step, flush=True)
                val = record.get("val") or {}
                self._tb_scalar(f"{prefix}/val_top1", eval_top1(val), step)
                if "val_loss" in val:
                    self._tb_scalar(f"{prefix}/val_loss", float(val["val_loss"]), step)
                if "lr" in record:
                    self._tb_scalar(f"{prefix}/lr", record.get("lr"), step)
                if self._writer is not None:
                    self._writer.flush()
            if on_flush is not None and self.flush_each_epoch:
                on_flush()

        return _on_epoch
