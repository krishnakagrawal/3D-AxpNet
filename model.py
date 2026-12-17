"""3D AxP-Net: axial-attention and gated dual-path network for 3D MRI reconstruction."""
import tensorflow as tf
from tensorflow.keras import Model, layers


class MultiHeadSelfAttention(layers.Layer):
    """Scaled dot-product self-attention over a [batch, length, channels] sequence."""

    def __init__(self, embed_dim, num_heads, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.head_dim = embed_dim // num_heads
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.output_dense = layers.Dense(embed_dim)
        self.dropout = layers.Dropout(dropout_rate)

    def _split_heads(self, x, batch, length):
        x = tf.reshape(x, [batch, length, self.num_heads, self.head_dim])
        return tf.transpose(x, [0, 2, 1, 3])

    def call(self, inputs, training=False):
        batch, length = tf.shape(inputs)[0], tf.shape(inputs)[1]
        q = self._split_heads(self.query_dense(inputs), batch, length)
        k = self._split_heads(self.key_dense(inputs), batch, length)
        v = self._split_heads(self.value_dense(inputs), batch, length)

        scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(tf.cast(self.head_dim, q.dtype))
        weights = self.dropout(tf.nn.softmax(scores, axis=-1), training=training)
        out = tf.transpose(tf.matmul(weights, v), [0, 2, 1, 3])
        return self.output_dense(tf.reshape(out, [batch, length, self.embed_dim]))

    def get_config(self):
        return {**super().get_config(), "embed_dim": self.embed_dim,
                "num_heads": self.num_heads, "dropout_rate": self.dropout_rate}


class MultiScaleAxialAttention(layers.Layer):
    """MSAA: weighted multi-scale convolutions, then parallel height and width attention."""

    def __init__(self, filters, heads_per_axis=1, kernel_i=3, kernel_j=5, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.heads_per_axis = heads_per_axis
        self.kernel_i = kernel_i
        self.kernel_j = kernel_j
        self.dropout_rate = dropout_rate
        self.conv_i = layers.Conv3D(filters, kernel_i, padding="same")
        self.conv_j = layers.Conv3D(filters, kernel_j, padding="same")
        self.height_attention = MultiHeadSelfAttention(filters, heads_per_axis, dropout_rate)
        self.width_attention = MultiHeadSelfAttention(filters, heads_per_axis, dropout_rate)
        self.dropout = layers.Dropout(dropout_rate)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)
        self.projection = None

    def build(self, input_shape):
        self.scale_weights = self.add_weight(
            name="scale_weights", shape=(2,), initializer="ones", trainable=True)
        if input_shape[-1] != self.filters:
            self.projection = layers.Conv3D(self.filters, 1)
        super().build(input_shape)

    def call(self, inputs, training=False):
        shape = tf.shape(inputs)
        b, d, h, w = shape[0], shape[1], shape[2], shape[3]
        f = self.filters

        lam = tf.nn.softmax(self.scale_weights)
        m = lam[0] * self.conv_i(inputs) + lam[1] * self.conv_j(inputs)

        # Height attention. H must be moved next to the channels BEFORE reshaping;
        # otherwise the sequences run along the width axis.
        x = tf.transpose(m, [0, 1, 3, 2, 4])                       # B, D, W, H, F
        x = self.height_attention(tf.reshape(x, [b * d * w, h, f]), training=training)
        o_h = tf.transpose(tf.reshape(x, [b, d, w, h, f]), [0, 1, 3, 2, 4])

        # Width attention
        x = self.width_attention(tf.reshape(m, [b * d * h, w, f]), training=training)
        o_w = tf.reshape(x, [b, d, h, w, f])

        attended = self.dropout((o_h + o_w) / 2.0, training=training)
        residual = inputs if self.projection is None else self.projection(inputs)
        return self.layer_norm(residual + attended)

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "heads_per_axis": self.heads_per_axis,
                "kernel_i": self.kernel_i, "kernel_j": self.kernel_j, "dropout_rate": self.dropout_rate}


class SliceChannelAttention(layers.Layer):
    """Squeeze-and-excitation computed separately for each depth slice."""

    def __init__(self, filters, reduction_ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.reduction_ratio = reduction_ratio
        self.dense1 = layers.Dense(max(filters // reduction_ratio, 4), activation="relu")
        self.dense2 = layers.Dense(filters, activation="sigmoid")

    def call(self, inputs):
        pooled = tf.reduce_mean(inputs, axis=[2, 3], keepdims=True)  # B, D, 1, 1, F
        return inputs * self.dense2(self.dense1(pooled))

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "reduction_ratio": self.reduction_ratio}


class GatedDualPathAggregation(layers.Layer):
    """GDPA: recalibrated and direct convolutional paths combined by a voxel-wise gate."""

    def __init__(self, filters, kernel_size=3, reduction_ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.reduction_ratio = reduction_ratio
        self.recalibrated_conv1 = layers.Conv3D(filters, kernel_size, padding="same", activation="relu")
        self.recalibrated_conv2 = layers.Conv3D(filters, kernel_size, padding="same")
        self.recalibrated_bn = layers.BatchNormalization()
        self.channel_attention = SliceChannelAttention(filters, reduction_ratio)
        self.direct_conv1 = layers.Conv3D(filters, kernel_size, padding="same", activation="relu")
        self.direct_conv2 = layers.Conv3D(filters, kernel_size, padding="same")
        self.direct_bn = layers.BatchNormalization()
        self.gate = layers.Conv3D(1, 1, activation="sigmoid")
        self.projection = None

    def build(self, input_shape):
        if input_shape[-1] != self.filters:
            self.projection = layers.Conv3D(self.filters, 1)
        super().build(input_shape)

    def call(self, inputs, training=False):
        u = inputs if self.projection is None else self.projection(inputs)
        r = self.recalibrated_bn(self.recalibrated_conv2(self.recalibrated_conv1(u)), training=training)
        r = self.channel_attention(r)
        s = self.direct_bn(self.direct_conv2(self.direct_conv1(u)), training=training)
        g = self.gate(u)
        return g * r + (1.0 - g) * s

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "kernel_size": self.kernel_size,
                "reduction_ratio": self.reduction_ratio}


class AsymmetricDecoderStage(layers.Layer):
    """Depth upsampling, in-plane upsampling, additive skip connection, refinement."""

    def __init__(self, filters, kernel_size=3, scale=2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.scale = scale
        r = scale
        self.depth_upsample = layers.Conv3DTranspose(filters, (r, 1, 1), strides=(r, 1, 1), padding="same")
        self.depth_bn = layers.BatchNormalization()
        self.inplane_upsample = layers.Conv3DTranspose(filters, (1, r, r), strides=(1, r, r), padding="same")
        self.inplane_bn = layers.BatchNormalization()
        self.skip_projection = layers.Conv3D(filters, 1)
        self.refine_conv1 = layers.Conv3D(filters, kernel_size, padding="same")
        self.refine_conv2 = layers.Conv3D(filters, kernel_size, padding="same")
        self.refine_bn = layers.BatchNormalization()

    def call(self, inputs, training=False):
        x, skip = inputs
        x = tf.nn.relu(self.depth_bn(self.depth_upsample(x), training=training))
        x = tf.nn.relu(self.inplane_bn(self.inplane_upsample(x), training=training))
        x = x + self.skip_projection(skip)
        x = self.refine_conv2(self.refine_conv1(x))
        return tf.nn.relu(self.refine_bn(x, training=training))

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "kernel_size": self.kernel_size,
                "scale": self.scale}


def build_axpnet(input_shape=(64, 128, 128, 3)):
    """Build 3D AxP-Net. D, H and W must each be divisible by 8."""
    inputs = layers.Input(shape=input_shape, name="input_volume")

    e0 = layers.Conv3D(16, 3, padding="same", name="stem_conv")(inputs)
    e0 = layers.BatchNormalization(name="stem_bn")(e0)
    e0 = layers.ReLU(name="stem_relu")(e0)

    e1 = GatedDualPathAggregation(32, name="e1_gdpa")(e0)
    e2 = MultiScaleAxialAttention(64, heads_per_axis=1, name="e2_msaa")(layers.MaxPool3D(2, name="pool1")(e1))
    e3 = GatedDualPathAggregation(128, name="e3_gdpa")(layers.MaxPool3D(2, name="pool2")(e2))
    b = MultiScaleAxialAttention(128, heads_per_axis=2, name="bottleneck_msaa")(layers.MaxPool3D(2, name="pool3")(e3))

    x3 = AsymmetricDecoderStage(64, name="x3_decoder")([b, e3])
    x2 = AsymmetricDecoderStage(32, name="x2_decoder")([x3, e2])
    x1 = AsymmetricDecoderStage(16, name="x1_decoder")([x2, e1])

    outputs = layers.Conv3D(1, 3, padding="same", activation="sigmoid", name="output_conv")(x1)
    return Model(inputs, outputs, name="AxP-Net-3D")


if __name__ == "__main__":
    net = build_axpnet()
    net.summary()
    print(f"Parameters: {net.count_params():,}")
