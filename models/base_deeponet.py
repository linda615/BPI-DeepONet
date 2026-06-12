import tensorflow as tf

class BaseDeepONet(tf.keras.Model):
    def __init__(self, trunk_layers, output_transform=None, activation='tanh'):
        super().__init__()
        self.trunk_net = self._make_mlp(trunk_layers, activation)
        self.b = tf.Variable(tf.zeros(1))
        self.output_transform = output_transform

    def _make_mlp(self, layers, activation):
        seq = [tf.keras.layers.Input(shape=(layers[0],))]
        for width in layers[1:-1]:
            seq.append(tf.keras.layers.Dense(width, activation=activation))
        seq.append(tf.keras.layers.Dense(layers[-1], activation=None))
        return tf.keras.Sequential(seq)

    def _apply_output_transform(self, raw_output, bc, x):
        if self.output_transform is not None:
            return self.output_transform(raw_output, bc, x)
        return raw_output

    def call(self, inputs):
        raise NotImplementedError