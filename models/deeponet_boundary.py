import tensorflow as tf

activation = tf.keras.activations.tanh


class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, width, dropout_rate=0.0):
        super().__init__()
        self.dense1 = tf.keras.layers.Dense(
            width,
            activation=activation,
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
        )
        self.dense2 = tf.keras.layers.Dense(
            width,
            activation=None,
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

    def call(self, x, training=False):
        residual = self.dense1(x)
        residual = self.dropout(residual, training=training)
        residual = self.dense2(residual)
        return x + residual


class BoundaryEmbedding(tf.keras.Model):
    def __init__(self, emb_dim=8, hidden_layers=None):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [64, 64]

        self.emb = tf.keras.layers.Embedding(input_dim=3, output_dim=emb_dim)

        self.mlp = tf.keras.Sequential()
        for h in hidden_layers:
            self.mlp.add(tf.keras.layers.Dense(h, activation=tf.nn.tanh))

    def call(self, bc_input):
        bc_input = tf.cast(bc_input, tf.int32)
        emb = self.emb(bc_input)  # (batch, 4, emb_dim)
        emb = tf.reshape(emb, [tf.shape(emb)[0], -1])  # (batch, 4*emb_dim)
        return self.mlp(emb)


class DeepONetBoundary(tf.keras.Model):
    """
    Unified class supporting:
    1) direct BC concatenation
    2) boundary embedding
    3) scalar-product fusion
    4) MLP mixing fusion
    5) optional output transform
    """

    def __init__(
        self,
        branch_input_dim,
        trunk_input_dim=2,
        branch_hidden=None,
        trunk_hidden=None,
        emb_dim=8,
        bc_layers=None,
        mix_layers=None,
        use_bem=True,
        use_mixing=False,
        output_transform=None,
    ):
        super().__init__()

        if branch_hidden is None:
            branch_hidden = [128, 128, 128, 128]
        if trunk_hidden is None:
            trunk_hidden = [128, 128, 128, 128]
        if bc_layers is None:
            bc_layers = [64, 64]
        if mix_layers is None:
            mix_layers = [128, 64]

        self.use_bem = use_bem
        self.use_mixing = use_mixing
        self.output_transform = output_transform

        # -------------------------
        # Branch net
        # -------------------------
        if self.use_bem:
            branch_in_dim = branch_input_dim
        else:
            branch_in_dim = branch_input_dim + 4  # direct BC concatenation

        self.branch_net = tf.keras.Sequential()
        self.branch_net.add(tf.keras.layers.Input(shape=(branch_in_dim,)))
        self.branch_net.add(
            tf.keras.layers.Dense(
                branch_hidden[0],
                activation=activation,
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
            )
        )
        for width in branch_hidden[1:]:
            self.branch_net.add(ResidualBlock(width))
        self.branch_net.add(
            tf.keras.layers.Dense(
                branch_hidden[-1],
                activation=None,
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
            )
        )

        # -------------------------
        # Boundary embedding
        # -------------------------
        if self.use_bem:
            self.bc_net = BoundaryEmbedding(emb_dim=emb_dim, hidden_layers=bc_layers)
            self.proj = tf.keras.layers.Dense(branch_hidden[-1], activation=None)

        # -------------------------
        # Trunk net
        # -------------------------
        self.trunk_net = tf.keras.Sequential()
        self.trunk_net.add(tf.keras.layers.Input(shape=(trunk_input_dim,)))
        self.trunk_net.add(
            tf.keras.layers.Dense(
                trunk_hidden[0],
                activation=activation,
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
            )
        )
        for width in trunk_hidden[1:]:
            self.trunk_net.add(ResidualBlock(width))
        self.trunk_net.add(
            tf.keras.layers.Dense(
                trunk_hidden[-1],
                activation=activation,
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42),
            )
        )

        # -------------------------
        # Mixing fusion
        # -------------------------
        if self.use_mixing:
            self.mixing_net = tf.keras.Sequential()
            for width in mix_layers:
                self.mixing_net.add(tf.keras.layers.Dense(width, activation=tf.nn.tanh))
            self.mixing_net.add(tf.keras.layers.Dense(1, activation=None))

        self.b = tf.Variable(tf.zeros(1), trainable=True, dtype=tf.float32)
        self.alpha = tf.Variable(1.0, trainable=True, dtype=tf.float32)

    def call(self, inputs, training=False):
        u, x, bc = inputs
        bc = tf.cast(bc, tf.int32)

        if self.use_bem:
            branch_feat = self.branch_net(u, training=training)
            bc_feat = self.bc_net(bc)
            branch_feat = tf.concat([branch_feat, bc_feat], axis=-1)
            branch_feat = self.proj(branch_feat)
        else:
            # direct concatenation baseline
            bc_float = tf.cast(bc, tf.float32)
            ubc = tf.concat([u, bc_float], axis=-1)
            branch_feat = self.branch_net(ubc, training=training)

        trunk_feat = self.trunk_net(x, training=training)

        if self.use_mixing:
            mix_input = tf.concat([branch_feat, trunk_feat], axis=-1)
            raw_output = self.mixing_net(mix_input, training=training) + self.b
        else:
            raw_output = tf.reduce_sum(branch_feat * trunk_feat, axis=1, keepdims=True) + self.b

        raw_output = self.alpha * raw_output

        if self.output_transform is not None:
            return self.output_transform(raw_output, bc, x)
        return raw_output