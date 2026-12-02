"""Gold-free TiReMGE adapter with a predetermined final forward pass.

Uses the pinned, unchanged Model.py/utils.py supplied through --core-root.
The prediction uses the 150th forward pass, before the final optimizer update.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--core-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--class-num", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    if args.steps <= 0 or args.class_num <= 1:
        raise ValueError("Invalid step count or class schema")
    import numpy as np
    import tensorflow as tf
    import tensorflow.python.ops.numpy_ops.np_config as np_config
    np_config.enable_numpy_behavior()
    sys.path.insert(0, str(args.core_root.resolve()))
    import Model
    from utils import dis_loss, get_adj, update_feature, update_reliability
    original_add_weight = tf.keras.layers.Layer.add_weight
    def compatible_add_weight(self, *values, **kwargs):
        if values and isinstance(values[0], str) and "name" not in kwargs and "shape" in kwargs:
            kwargs["name"] = values[0]
            values = values[1:]
        return original_add_weight(self, *values, **kwargs)
    tf.keras.layers.Layer.add_weight = compatible_add_weight

    objects, workers, object_index, source_index, labels, pairs = {}, {}, [], [], [], set()
    with args.answer.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.reader(handle)):
            if index == 0 and row == ["object", "worker", "label"]:
                continue
            obj, worker, label = map(int, row)
            if not 0 <= label < args.class_num or (obj, worker) in pairs:
                raise ValueError("Invalid label or duplicate annotation")
            pairs.add((obj, worker))
            objects.setdefault(obj, len(objects)); workers.setdefault(worker, len(workers))
            object_index.append(objects[obj]); source_index.append(workers[worker]); labels.append(label)
    object_index = np.asarray(object_index, dtype=np.int32)
    source_index = np.asarray(source_index, dtype=np.int32)
    object_num, source_num = len(objects), len(workers)
    if not object_num or not source_num:
        raise ValueError("No annotations")
    edges = np.vstack([object_index, source_index + object_num])
    claims = tf.one_hot(indices=np.asarray(labels, dtype=np.int32), depth=args.class_num)
    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    adj1, adj2 = get_adj(edges, object_num + source_num)
    model = Model.TiReMGE(node_num=object_num + source_num, source_num=source_num, class_num=args.class_num)
    optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=args.learning_rate)
    reliability = np.ones(shape=(source_num,), dtype=np.float32) / source_num
    x = update_feature([object_index, source_index, claims], reliability, object_num, source_num)
    for step in range(args.steps):
        with tf.GradientTape() as tape:
            embedding = model([x, adj1.astype(np.int32), adj2.astype(np.int32)], training=True)
            reliability = update_reliability(embedding, [object_index, source_index, claims], source_num, reliability)
            loss = dis_loss(embedding, [object_index, source_index, claims], reliability, source_num)
        value = float(loss)
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite loss at step {step}")
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        x = update_feature([object_index, source_index, claims], reliability, object_num, source_num)
        print(f"step={step}\tloss={value:.6f}", flush=True)
    logits = embedding.numpy()[:object_num]
    pred = tf.argmax(logits, axis=-1, output_type=tf.int32).numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "object_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["object", "pred"])
        writer.writerows((obj, int(pred[i])) for obj, i in objects.items())


if __name__ == "__main__":
    main()
