"""Baseline networks compared with 3D AxP-Net.

These are the implementations used in this study. They follow the general idea of the
cited architectures but are not the original authors' code. All of them take the same
(D, H, W, 3) input and return a (D, H, W, 1) volume with values between 0 and 1.
"""
import tensorflow as tf
from tensorflow.keras import Model, layers

from model import MultiHeadSelfAttention


def _conv_bn_relu(x, filters, repeats=1):
    for _ in range(repeats):
        x = layers.Conv3D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return x


# ---------------------------------------------------------------- 3D VAE
class LatentSampling(layers.Layer):
    """Samples the latent vector in training, uses its mean at test time, and adds the KL loss."""

    def __init__(self, kl_weight=0.1, **kwargs):
        super().__init__(**kwargs)
        self.kl_weight = kl_weight

    def call(self, inputs, training=False):
        mu, logvar = inputs
        kl = -0.5 * tf.reduce_mean(1.0 + logvar - tf.square(mu) - tf.exp(logvar))
        self.add_loss(self.kl_weight * kl)
        if training:
            return mu + tf.random.normal(tf.shape(mu)) * tf.exp(0.5 * logvar)
        return mu

    def get_config(self):
        return {**super().get_config(), "kl_weight": self.kl_weight}


def build_vae(input_shape=(64, 128, 128, 3), latent_dim=256, kl_weight=0.1):
    d, h, w = (s // 8 for s in input_shape[:3])
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv3D(filters, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    mu = layers.Dense(latent_dim, name="latent_mean")(x)
    logvar = layers.Dense(latent_dim, name="latent_logvar")(x)
    z = LatentSampling(kl_weight, name="sampling")([mu, logvar])
    x = layers.Dense(128 * d * h * w, activation="relu")(z)
    x = layers.Reshape((d, h, w, 128))(x)
    for filters in (64, 32, 16):
        x = layers.Conv3DTranspose(filters, 3, strides=2, padding="same", activation="relu")(x)
    outputs = layers.Conv3D(1, 3, padding="same", activation="sigmoid")(x)
    return Model(inputs, outputs, name="VAE-3D")


# ---------------------------------------------------------------- 3D GAN
def build_gan_generator(input_shape=(64, 128, 128, 3)):
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for i, filters in enumerate((64, 128, 256, 512)):
        x = layers.Conv3D(filters, 4, strides=2, padding="same")(x)
        if i > 0:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    for filters in (256, 128, 64, 32):
        x = layers.Conv3DTranspose(filters, 4, strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    outputs = layers.Conv3D(1, 3, padding="same", activation="sigmoid")(x)
    return Model(inputs, outputs, name="GAN-3D-generator")


def build_gan_discriminator(input_shape=(64, 128, 128, 1)):
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for i, filters in enumerate((64, 128, 256, 512)):
        x = layers.Conv3D(filters, 4, strides=2, padding="same")(x)
        if i > 0:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(layers.Flatten()(x))
    return Model(inputs, outputs, name="GAN-3D-discriminator")


# ---------------------------------------------------------------- 3D UNet
def build_unet(input_shape=(64, 128, 128, 3)):
    inputs = layers.Input(shape=input_shape)
    x, skips = inputs, []
    for filters in (32, 64, 128, 256):
        x = _conv_bn_relu(x, filters, repeats=2)
        skips.append(x)
        x = layers.MaxPool3D(2)(x)
    x = _conv_bn_relu(x, 512, repeats=2)
    for filters, skip in zip((256, 128, 64, 32), reversed(skips)):
        x = layers.Conv3DTranspose(filters, 2, strides=2, padding="same")(x)
        x = _conv_bn_relu(layers.Concatenate()([x, skip]), filters, repeats=2)
    outputs = layers.Conv3D(1, 1, activation="sigmoid")(x)
    return Model(inputs, outputs, name="UNet-3D")


# ---------------------------------------------------------------- 3D DenseUNet
def build_denseunet(input_shape=(64, 128, 128, 3), growth_rate=32, block_layers=(3, 4, 5, 4, 3)):
    def dense_block(x, num_layers):
        for _ in range(num_layers):
            y = layers.ReLU()(layers.BatchNormalization()(x))
            y = layers.Conv3D(growth_rate, 3, padding="same")(y)
            x = layers.Concatenate()([x, y])
        return x

    def transition_down(x, filters):
        x = layers.ReLU()(layers.BatchNormalization()(x))
        return layers.MaxPool3D(2)(layers.Conv3D(filters, 1)(x))

    inputs = layers.Input(shape=input_shape)
    x = _conv_bn_relu(inputs, 64)
    d1 = dense_block(x, block_layers[0])
    d2 = dense_block(transition_down(d1, 128), block_layers[1])
    x = dense_block(transition_down(d2, 256), block_layers[2])
    x = layers.Conv3DTranspose(128, 3, strides=2, padding="same")(x)
    x = dense_block(layers.Concatenate()([x, d2]), block_layers[3])
    x = layers.Conv3DTranspose(64, 3, strides=2, padding="same")(x)
    x = dense_block(layers.Concatenate()([x, d1]), block_layers[4])
    outputs = layers.Conv3D(1, 3, padding="same", activation="sigmoid")(x)
    return Model(inputs, outputs, name="DenseUNet-3D")


# ---------------------------------------------------------------- 3D HybridUNet
class PositionEmbedding(layers.Layer):
    """Adds one learnable vector per token. Every token gets its own position."""

    def build(self, input_shape):
        self.embedding = self.add_weight(
            name="embedding", shape=(int(input_shape[1]), int(input_shape[2])),
            initializer="uniform", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.embedding


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.ff_dim, self.dropout_rate = ff_dim, dropout_rate
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads, dropout_rate)
        self.ffn1 = layers.Dense(ff_dim, activation="relu")
        self.ffn2 = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, inputs, training=False):
        x = self.dropout1(self.attention(inputs, training=training), training=training)
        x = self.norm1(inputs + x)
        y = self.dropout2(self.ffn2(self.ffn1(x)), training=training)
        return self.norm2(x + y)

    def get_config(self):
        return {**super().get_config(), "embed_dim": self.embed_dim, "num_heads": self.num_heads,
                "ff_dim": self.ff_dim, "dropout_rate": self.dropout_rate}


def build_hybridunet(input_shape=(64, 128, 128, 3)):
    d, h, w = (s // 8 for s in input_shape[:3])
    inputs = layers.Input(shape=input_shape)
    x, skips = _conv_bn_relu(inputs, 32), []
    for filters in (64, 128, 256):
        x = _conv_bn_relu(x, filters, repeats=2)
        skips.append(x)
        x = layers.MaxPool3D(2)(x)
    x = layers.Reshape((d * h * w, 256))(x)
    x = PositionEmbedding()(x)
    for _ in range(2):
        x = TransformerBlock(embed_dim=256, num_heads=8, ff_dim=512)(x)
    x = layers.Reshape((d, h, w, 256))(x)
    for filters, skip in zip((128, 64, 32), reversed(skips)):
        x = layers.Conv3DTranspose(filters, 2, strides=2, padding="same")(x)
        x = _conv_bn_relu(layers.Concatenate()([x, skip]), filters, repeats=2)
    outputs = layers.Conv3D(1, 3, padding="same", activation="sigmoid")(x)
    return Model(inputs, outputs, name="HybridUNet-3D")
