"""Train and compare MindSpore experiments on the prepared GTSRB dataset."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import mindspore as ms
from mindspore import dataset as ds, nn
from mindspore.train import Callback, LossMonitor, Model
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from models import LeNet, ResNet18
from prepare_data import NUM_CLASSES

EXPERIMENTS = {
    "lenet": (LeNet, "clean"),
    "resnet18": (ResNet18, "clean"),
    "resnet18_aug": (ResNet18, "augment"),
    "resnet18_brightness": (ResNet18, "augment_brightness"),
    "resnet18_blur": (ResNet18, "augment_blur"),
}
EXPERIMENT_GROUPS = {
    "all": ("lenet", "resnet18", "resnet18_aug"),
    "ablation": ("resnet18_brightness", "resnet18_blur"),
}
TEST_CONDITIONS = ("clean", "low_light", "blur")
IMAGE_SIZE = 32


def read_manifest(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        rows = [(root / row["path"], int(row["label"])) for row in csv.DictReader(source)]
    if not rows:
        raise ValueError("The {} manifest is empty.".format(name))
    return rows


class SignImages:
    def __init__(self, rows, mode):
        self.rows = rows
        self.mode = mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(path) as source:
            image = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR,
            )

        if self.mode in ("augment", "augment_brightness", "augment_blur"):
            if self.mode != "augment_blur" and random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.45, 1.3))
            if self.mode != "augment_brightness" and random.random() < 0.35:
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.5)))
        elif self.mode == "low_light":
            image = ImageEnhance.Brightness(image).enhance(0.40)
        elif self.mode == "blur":
            image = image.filter(ImageFilter.GaussianBlur(1.6))

        pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        return np.ascontiguousarray(pixels.transpose(2, 0, 1)), np.int32(label)


def make_dataset(rows, mode, args, training=False):
    data = ds.GeneratorDataset(
        SignImages(rows, mode),
        column_names=["image", "label"],
        shuffle=training,
        num_parallel_workers=args.workers,
        python_multiprocessing=False,
    )
    return data.batch(args.batch_size, drop_remainder=training)


class BestCheckpoint(Callback):
    """Keep the model with the best validation accuracy and record the training history."""

    def __init__(self, network, output):
        super().__init__()
        self.network = network
        self.checkpoint = output / "best.ckpt"
        self.history = output / "history.csv"
        self.best_accuracy = -1.0
        self.best_epoch = 0
        self.history.write_text(
            "epoch,last_train_batch_loss,val_accuracy\n", encoding="utf-8",
        )

    def on_train_epoch_end(self, run_context):
        params = run_context.original_args()
        accuracy = float(params.eval_results["acc"])
        loss = params.net_outputs
        if isinstance(loss, (list, tuple)):
            loss = loss[0]
        loss = float(np.asarray(loss.asnumpy()).mean())
        epoch = int(params.cur_epoch_num)
        if not np.isfinite(loss) or not np.isfinite(accuracy):
            raise RuntimeError("Training or validation returned a non-finite value.")
        if accuracy > self.best_accuracy:
            ms.save_checkpoint(self.network, str(self.checkpoint))
            self.best_accuracy = accuracy
            self.best_epoch = epoch
        with self.history.open("a", encoding="utf-8", newline="") as log:
            csv.writer(log).writerow((epoch, loss, accuracy))
        print(
            "epoch={} last_train_batch_loss={:.4f} val_acc={:.2%} best_epoch={}".format(
                epoch, loss, accuracy, self.best_epoch,
            ),
            flush=True,
        )


def test_network(network, dataset):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    network.set_train(False)
    for images, labels in dataset.create_tuple_iterator(num_epochs=1):
        predictions = network(images).asnumpy().argmax(axis=1)
        actual = labels.asnumpy().astype(np.int64)
        indices = NUM_CLASSES * actual + predictions
        confusion += np.bincount(indices, minlength=NUM_CLASSES ** 2).reshape(confusion.shape)

    totals_by_label = confusion.sum(axis=1)
    totals_by_prediction = confusion.sum(axis=0)
    true_positives = confusion.diagonal()
    denominator = totals_by_label + totals_by_prediction
    class_f1 = np.divide(
        2 * true_positives, denominator,
        out=np.zeros(NUM_CLASSES, dtype=float), where=denominator != 0,
    )
    return confusion, true_positives.sum() / confusion.sum(), class_f1.mean()


def run_experiment(name, train_rows, val_rows, test_rows, args, output):
    network_class, train_mode = EXPERIMENTS[name]
    experiment_dir = output / name
    experiment_dir.mkdir()
    ms.set_seed(args.seed)
    ds.config.set_seed(args.seed)
    random.seed(args.seed)

    training = make_dataset(train_rows, train_mode, args, training=True)
    validation = make_dataset(val_rows, "clean", args)
    step_count = training.get_dataset_size()
    if step_count == 0:
        raise ValueError("The batch size is larger than the training set.")
    network = network_class(NUM_CLASSES)
    optimizer = nn.Adam(network.trainable_params(), learning_rate=args.learning_rate)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    model = Model(network, loss_fn=loss, optimizer=optimizer, metrics={"acc"})
    best = BestCheckpoint(network, experiment_dir)

    print("\n=== {} | batches per epoch={} ===".format(name, step_count), flush=True)
    model.fit(
        args.epochs, training, validation,
        callbacks=[LossMonitor(per_print_times=min(100, step_count)), best],
        dataset_sink_mode=args.dataset_sink,
        valid_dataset_sink_mode=False,
    )
    weights = ms.load_checkpoint(str(best.checkpoint))
    missing, unused = ms.load_param_into_net(network, weights, strict_load=True)
    if missing or unused:
        raise RuntimeError("Checkpoint mismatch: missing={}, unused={}".format(missing, unused))

    results = []
    for condition in TEST_CONDITIONS:
        test_data = make_dataset(test_rows, condition, args)
        matrix, accuracy, macro_f1 = test_network(network, test_data)
        matrix_path = experiment_dir / "confusion_{}.csv".format(condition)
        np.savetxt(matrix_path, matrix, fmt="%d", delimiter=",")
        results.append((name, condition, len(test_rows), accuracy, macro_f1, best.best_epoch))
        print("{} | {} | accuracy {:.2%} | macro-F1 {:.4f}".format(
            name, condition, accuracy, macro_f1,
        ), flush=True)
    return results


def quick_check(args):
    """Run the real training path on one synthetic batch per network."""
    args.epochs = 1
    args.batch_size = 8
    experiments = EXPERIMENT_GROUPS.get(args.experiment, (args.experiment,))
    if args.experiment == "all":
        experiments = ("lenet", "resnet18_aug")
    print("Quick check: synthetic images, one training batch per model.", flush=True)

    rng = np.random.RandomState(args.seed)
    with TemporaryDirectory(prefix="gtsrb-quick-check-") as directory:
        root = Path(directory)
        splits = []
        for split in ("train", "val", "test"):
            rows = []
            for index in range(args.batch_size):
                pixels = rng.randint(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
                path = root / "{}-{}.png".format(split, index)
                Image.fromarray(pixels).save(path)
                rows.append((path, index))
            splits.append(rows)

        train_rows, val_rows, test_rows = splits
        for name in experiments:
            run_experiment(name, train_rows, val_rows, test_rows, args, root)

    print("QUICK CHECK PASSED on {}".format(args.device), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("data/gtsrb"), type=Path)
    parser.add_argument("--output", type=Path, help="A new output directory (default: runs/<timestamp>)")
    parser.add_argument(
        "--experiment", choices=tuple(EXPERIMENT_GROUPS) + tuple(EXPERIMENTS), default="all",
        help="Use all for the original three groups or ablation for the two single-augmentation groups",
    )
    parser.add_argument("--device", choices=("Ascend", "GPU", "CPU"), default="Ascend")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick-check", action="store_true",
        help="Train on synthetic images with one batch per model, without GTSRB",
    )
    parser.add_argument(
        "--no-sink", action="store_true",
        help="Feed batches from the host while keeping the requested training device",
    )
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.workers) < 1:
        parser.error("--epochs, --batch-size and --workers must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite.")

    if args.quick_check and args.output is not None:
        parser.error("--quick-check uses temporary output and does not accept --output.")

    if hasattr(ms, "set_device"):
        ms.set_context(mode=ms.GRAPH_MODE)
        ms.set_device(args.device)
    else:
        ms.set_context(mode=ms.GRAPH_MODE, device_target=args.device)
    device = ms.get_context("device_target")
    if device != args.device:
        raise RuntimeError("Requested {}; MindSpore selected {}.".format(args.device, device))
    args.dataset_sink = device == "Ascend" and not args.no_sink
    print("MindSpore {} | device {} | dataset_sink={}".format(
        ms.__version__, device, args.dataset_sink,
    ), flush=True)
    if args.quick_check:
        quick_check(args)
        return

    root = args.data_dir.resolve()
    train_rows = read_manifest(root, "train")
    val_rows = read_manifest(root, "val")
    test_rows = read_manifest(root, "test")
    print("train={} | val={} | test={}".format(
        len(train_rows), len(val_rows), len(test_rows),
    ), flush=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or Path("runs") / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(
        vars(args), data_dir=str(root), output=str(output), mindspore=ms.__version__,
        sizes={"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
    )
    (output / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    experiments = EXPERIMENT_GROUPS.get(args.experiment, (args.experiment,))
    columns = ("experiment", "test_condition", "samples", "accuracy", "macro_f1", "best_epoch")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(columns)
        report.flush()
        for name in experiments:
            writer.writerows(run_experiment(name, train_rows, val_rows, test_rows, args, output))
            report.flush()
    print("Results saved to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

