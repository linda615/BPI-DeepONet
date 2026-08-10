from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # -------------------------
    # Domain
    # -------------------------
    a: float = 1.0
    b: float = 1.0
    D: float = 1.0
    nu: float = 0.3

    # -------------------------
    # Data
    # -------------------------
    num_train_samples: int = 200
    num_val_samples: int = 50
    num_test_samples: int = 50
    num_truth_val_samples: int = 10       # 小型真值验证集，先别太大
    ref_val_load_ids: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    ref_val_bc_names: List[str] = field(default_factory=lambda: ["SSSS", "SSCC", "CCSS"]) 
    
    truth_val_every: int = 100            # 每隔多少 epoch 做一次真值验证
    truth_val_grid_size: int = 41         # 与你当前解析解评估一致
    truth_val_num_terms: int = 31         # SSSS 用
    save_best_by_truth: bool = True       # 按 truth relL2 选 best checkpoint
    levy_num_terms:int = 9                #SSCC / CCSS 用

    sensor_seed: int = 1234 
    train_seed: int = 2024
    val_seed: int = 2025
    test_seed: int = 2026
    
    num_points_per_axis: int = 32
    corner_radius: float = 0.1
    corner_m: int = 0

    length_scale_min: float = 0.2
    length_scale_max: float = 1.2
    rff_features: int = 1000

    # -------------------------
    # Training
    # -------------------------
    batch_size: int = 10
    epochs: int = 5000
    seed: int = 42
    
    # -1.0 表示均布载荷
    # -2.0 表示正弦载荷
    l_values: List[float] = field(default_factory=lambda: [0.8])

    train_l_ratios: List[float] = field(default_factory=lambda: [1])
    val_l_ratios: List[float] = field(default_factory=lambda: [1])
    test_l_ratios: List[float] = field(default_factory=lambda: [1])
    stratified_ratios: List[float] = field(default_factory=lambda: [1])
    
    val_every: int = 100 #每200 个 epoch 跑一次验证
    ref_val_every: int = 100 #每100个 epoch 跑一次真值验证
    save_every: int = 1000
    save_best_by_val: bool = True
    best_ckpt_name: str = "best_val_weights"
    
    lambda_pde: float = 3.0
    lambda_bc: float = 4.0
    lambda_modal = 0.0

    # Fixed physical-scale normalization for residual losses.
    # q_scale is the characteristic load scale; for the current data q0=1.
    normalize_loss: bool = True
    loss_q_scale: float = 1.0
    loss_scale_eps: float = 1e-8
    
    # -------------------------
    # Optimizer
    # -------------------------
    lr_boundaries_epoch: List[int] = field(default_factory=lambda: [600, 1200, 1800])
    lr_values: List[float] = field(default_factory=lambda: [3e-4, 1e-4, 3e-5, 1e-5])
    clipnorm: float = 1.0

    background_q0: float = 1.0
    background_alpha: float = 0.2
    background_clip_positive: bool = False
    
    # -------------------------
    # Model
    # branch_input_dim 会在运行时自动替换
    # -------------------------
    branch_hidden: List[int] = field(default_factory=lambda: [128, 128, 128, 128])
    trunk_hidden: List[int] = field(default_factory=lambda: [128, 128, 128, 128])

    emb_dim: int = 8
    bc_layers: List[int] = field(default_factory=lambda: [64, 64])
    mix_layers: List[int] = field(default_factory=lambda: [128, 64])

    use_mixing: bool = True
    use_output_transform: bool = True

    # -------------------------
    # Save
    # -------------------------
    save_dir: str = "outputs_ssss_ls_0.8"

    @property
    def trunk_input_dim(self) -> int:
        return 2
