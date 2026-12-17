"""Print parameters and multiply-accumulate operations (MACs) of every network.

MACs are counted during one forward pass over convolutions, transposed convolutions and
matrix products. Bias, normalization and activations are not counted.
"""
import numpy as np
import tensorflow as tf

from train import MODELS

INPUT_SHAPE = (64, 128, 128, 3)


def count_macs(model, input_shape=INPUT_SHAPE):
    kinds = []

    @tf.function
    def forward(x):
        model(x, training=False)
        shapes = []
        for op in tf.compat.v1.get_default_graph().get_operations():
            if op.type.startswith("Conv3D"):
                kinds.append((op.type, False))
            elif op.type == "MatMul":
                kinds.append((op.type, op.get_attr("transpose_a")))
            elif op.type.startswith("BatchMatMul"):
                kinds.append((op.type, op.get_attr("adj_x")))
            else:
                continue
            shapes.append([tf.shape(t) for t in (*op.inputs, op.outputs[0])])
        return shapes

    shapes = forward(tf.zeros((1, *input_shape)))  # also fills `kinds`
    total = 0
    for (kind, transposed), shape in zip(kinds, shapes):
        *inputs, output = [s.numpy() for s in shape]
        if kind == "Conv3D":
            total += int(np.prod(inputs[1])) * int(np.prod(output[1:4]))
        elif kind.startswith("Conv3D"):  # transposed convolution
            total += int(np.prod(inputs[1])) * int(np.prod(inputs[2][1:4]))
        else:
            total += int(np.prod(output)) * int(inputs[0][-2 if transposed else -1])
    return total


if __name__ == "__main__":
    print(f"{'Model':<14}{'Parameters (M)':>16}{'GMACs':>12}")
    for name, build in MODELS.items():
        net = build(INPUT_SHAPE)
        print(f"{name:<14}{net.count_params() / 1e6:>16.2f}{count_macs(net) / 1e9:>12.1f}", flush=True)
        tf.keras.backend.clear_session()
