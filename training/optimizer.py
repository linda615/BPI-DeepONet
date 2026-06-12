import tensorflow as tf


def build_optimizer(cfg, num_steps_per_epoch):
    boundaries = [e * num_steps_per_epoch for e in cfg.lr_boundaries_epoch]
    lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        boundaries=boundaries,
        values=cfg.lr_values,
    )
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,
        clipnorm=cfg.clipnorm,
    )
    return optimizer