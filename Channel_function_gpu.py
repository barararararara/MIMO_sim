import numpy as np
import Channel_functions as channel
import pandas as pd
import torch
import time
import math
from dataclasses import dataclass, field

MMSE_WEIGHT_MODEL = "unequal_layer_power_v1"

@dataclass
class SystemConfig:
    # デバイス設定
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # アンテナパラメータ
    Q: int = 16  # 各サブアレーの一辺のアンテナ素子数
    V: int = 12  # サブアレー数
    U: int = 8   # UEのアンテナ素子数
    K: int = 2000 # サブキャリア数
    
    # 周波数パラメータ (2000サブキャリア)
    f_GHz: torch.Tensor = field(default_factory=lambda: torch.linspace(141.50025, 142.49975, 2000))
    
    # 電力・雑音パラメータ
    Pu_dBm: float = 10.0      # UEの送信電力(dBm)
    Pt_mW: float = 1000/2000  # 基地局送信電力(mW/サブキャリア)
    P_noise_mW: float = 6.31e-12 # 雑音電力(mW)
    # 雑音の標準偏差(実部・虚部それぞれ) = sqrt(P_noise_mW/2)。チャネル推定雑音(パイロット)と、
    # 受信側MMSE重みの計算に入れる雑音(CPU版の noise_dash_dash / N_dash_dash_ly)で共通に使う。
    noise_std: float = 1.778e-6
    # Total UE power in total mode; beam search/sequential pilots use one element.
    pilot_method: str = "hadamard"  # or "sequential_average"
    pilot_power_mode: str = "total"  # split Pu among U elements; "per_antenna" reproduces old runs
    pilot_repetitions: int = 10  # sequential_average only

    @property
    def lam(self):
        # 計算時に常に最新のdeviceにいることを保証
        return 0.3 / self.f_GHz.to(self.device)

    @property
    def lam_cen(self):
        # 中心周波数(142.0GHz)の波長
        return 0.3 / 142.0

def hadamard_pilot_matrix(U, power_mode, device, dtype):
    """Rows: UE antennas; columns: pilot times. Power is relative to Pu/K.

    Per-antenna: X X^H = U I. Total-power: X X^H = I.
    Channel and beam weights must stay constant over the U pilot times.
    """
    if U < 1 or U & (U - 1):
        raise ValueError("Hadamard pilots require a power-of-two U")
    if power_mode not in ("per_antenna", "total"):
        raise ValueError("Unknown pilot_power_mode")
    x = torch.ones((1, 1), device=device, dtype=dtype)
    while x.shape[0] < U:
        x = torch.cat((torch.cat((x, x), 1), torch.cat((x, -x), 1)), 0)
    return x if power_mode == "per_antenna" else x / math.sqrt(U)


def estimate_hadamard_channel(h, noise, power_mode="total"):
    """h: (batch, UE, panel, carrier); noise's second axis is pilot time.

    Noise is receiver noise divided by sqrt(Pu/K), before despreading.
    """
    if h.shape != noise.shape:
        raise ValueError("Pilot noise and channel shapes must match")
    x = hadamard_pilot_matrix(h.shape[1], power_mode, h.device, h.dtype)
    received = torch.einsum("ut,buvk->btvk", x, h) + noise
    energy = h.shape[1] if power_mode == "per_antenna" else 1
    return torch.einsum("ut,btvk->buvk", x.conj(), received) / energy


def calc_Pr_batched(lam, d, chi_batch, scenario, Pt_dBm=10, do=1.0):
    if scenario == 'InH':
        n = 1.8
    elif scenario == 'InF':
        n = 1.7
    
    fspl = 20 * torch.log10(4 * torch.pi * do / lam)
    PL = fspl + 10*n*math.log10(d/do) + chi_batch  # d, do はスカラーのfloatなのでmath.log10を使う
    Pr_dbm = Pt_dBm - PL
    
    return Pr_dbm

def abs_timedelays_batched(d, batch):
    """
    バッチ分の絶対遅延を一括計算する (B, N, M)
    d: 通信距離 (m)
    batch['tau']: クラスタ遅延 (B, N)
    batch['rho']: サブパス遅延 (B, N, M)
    """
    c = 0.3  # 光速 m/ns
    t0 = d / c  # 直接波の到達時間 (ns)

    # --- GPUでの一括計算 (B, N, M) ---
    t_nm = t0 + batch['tau'].unsqueeze(-1) + batch['rho'] #
    
    return t_nm

def Mirror_UE_positions_batched(d, batch, theta_rad, phi_rad):
    """
    バッチ分のミラーUE座標を一括計算する (B, N, M, 3)
    d: 通信距離 (m)
    batch: パディング済みデータ (B, N, M)
    theta_rad, phi_rad: ステップ3で算出したラジアン角度 (B, N, M)
    """
    # --- 1. 距離 R の一括計算 (B, N, M) ---
    R = d + 0.3 * (batch['tau'].unsqueeze(-1) + batch['rho']) #
    # 全バッチ (B) に対して一斉適用
    R[:, 0, 0] = d

    # --- 2. デカルト座標 (x, y, z) への変換 (B, N, M) ---
    cos_theta = torch.cos(theta_rad)
    
    x = R * cos_theta * torch.cos(phi_rad)
    y = R * cos_theta * torch.sin(phi_rad)
    z = R * torch.sin(theta_rad)

    # --- 3. 座標のスタック (B, N, M, 3) ---
    MUE_coordinates = torch.stack([x, y, z], dim=-1)
    
    return R, MUE_coordinates

def calc_anntena_xyz_Ssub_gpu(lam_cen, V, Q, Ssub_lam, device='cuda'):
    """
    基地局サブアレーの3D座標を一括計算する (V, Q, Q, 3)
    lam: 中心周波数の波長 (m)
    V: サブアレー総数 (12)
    Q: サブアレー一辺の素子数 (16)
    """
    S_sub = Ssub_lam * lam_cen # サブアレー間の追加間隔
    p = lam_cen / 2 # 素子間隔 (λ/2)
    Vf = V // 3 # 1面あたりのサブアレー数 (4)
    
    # サブアレーの配置に必要な全幅 L
    L = (Q + 1) * p * Vf + (Vf - 1) * S_sub 
    
    # 座標格納用テンソル (V, Q, Q, 3)
    subarray_v_qy_qz = torch.zeros((V, Q, Q, 3), device=device, dtype=torch.float32)
    
    # サブアレー内の素子インデックスグリッドを作成
    # indexing="ij" で元の numpy と挙動を合わせます
    qy_idx, qz_idx = torch.meshgrid(
        torch.arange(Q, device=device), 
        torch.arange(Q, device=device), 
        indexing="ij"
    )
    
    # 全面に共通する z 座標（高さ方向）
    z = lam_cen / 2 + qz_idx * p

    for v in range(V):
        if 0 <= v < Vf:
            # -------- 0°面（正面） --------
            x_v = L / (2 * math.sqrt(3))
            y_v = -L/2 + p * (1 + (Q + 1) * v) + S_sub * v
            
            # qy_idx は整数テンソルなので、full_like にdtypeを指定しないと x_v(数cm〜数十cm)が
            # 整数に切り捨てられて0になり、0°面(v=0..3)のx座標が狂っていた。
            x_vqyqz = torch.full_like(qy_idx, x_v, dtype=torch.float32)
            y_vqyqz = y_v + qy_idx * p
            coords = torch.stack([x_vqyqz, y_vqyqz, z], dim=-1)

        elif Vf <= v < 2 * Vf:
            # -------- 120°面 --------
            v_rel = v - Vf
            x_v = L/(2*math.sqrt(3)) - (math.sqrt(3)/2) * (p*(1 + (Q+1)*v_rel) + S_sub*v_rel)
            y_v = L/2 - 0.5 * p * (1 + (Q+1)*v_rel) - 0.5 * S_sub * v_rel
            
            x_vqyqz = x_v - (math.sqrt(3)/2) * p * qy_idx
            y_vqyqz = y_v - qy_idx * p / 2
            coords = torch.stack([x_vqyqz, y_vqyqz, z], dim=-1)

        else:
            # -------- 240°面 --------
            v_rel = v - 2 * Vf
            x_v = -L/math.sqrt(3) + (math.sqrt(3)/2) * (p*(1 + (Q+1)*v_rel) + S_sub*v_rel)
            y_v = -0.5 * p * (1 + (Q+1)*v_rel) - 0.5 * S_sub * v_rel
            
            x_vqyqz = x_v + (math.sqrt(3)/2) * p * qy_idx
            y_vqyqz = y_v - qy_idx * p / 2
            coords = torch.stack([x_vqyqz, y_vqyqz, z], dim=-1)

        subarray_v_qy_qz[v] = coords

    return subarray_v_qy_qz

def distance_to_eachanntena_batched(MUE_coordinates, subarray_v_qy_qz):
    """
    バッチ分の全サブパス・全アンテナ素子間の距離を一括計算
    MUE_coordinates: (B, N, M, 3) -> バッチ分のUE鏡像座標
    subarray_v_qy_qz: (V, Q, Q, 3) -> 基地局アンテナの固定座標
    """
    B, N, M, _ = MUE_coordinates.shape # バッチサイズ, クラスタ数, サブパス数
    V, Q, _, _ = subarray_v_qy_qz.shape # サブアレー数, 素子数

    # --- GPUブロードキャスト用の次元拡張 (View) ---
    # UE座標: (B, N, M, 1, 1, 1, 3) に拡張
    ue_exp = MUE_coordinates.view(B, N, M, 1, 1, 1, 3) #
    
    # BS座標: (1, 1, 1, V, Q, Q, 3) に拡張
    bs_exp = subarray_v_qy_qz.view(1, 1, 1, V, Q, Q, 3) #

    # --- バッチ分の全素子間距離を並列計算 ---
    r_batch = torch.norm(ue_exp - bs_exp, dim=-1) #

    # 結果の形状: (B, N, M, V, Q, Q)
    return r_batch

def calc_all_angles_batched(batch, MUE_coordinates, subarray_v_qy_qz):
    """
    バッチ分の全サブアレーにおける4つの物理角度を一括計算する
    出力: phi_v, theta_v, varphi_v, eta_v (すべてラジアン、形状: B, V, N, M)
    """
    # --- 1. サブアレー中心と相対座標の計算 ---
    # 基地局サブアレーの中心座標 (V, 3)
    sub_center = subarray_v_qy_qz.mean(dim=(1, 2)) #

    # バッチ分の差分ベクトル (B, N, M, V, 3)
    diff = MUE_coordinates.unsqueeze(3) - sub_center.view(1, 1, 1, -1, 3) #
    
    dx, dy, dz = diff[..., 0], diff[..., 1], diff[..., 2] #
    r = torch.norm(diff, dim=-1) # 各サブアレー中心からの距離

    # --- 2. サブアレーごとの個別角度 (phi_v, theta_v) ---
    # ラジアンで算出し、次元を (B, V, N, M) に整える
    phi_rad_v = torch.atan2(dy, dx).permute(0, 3, 1, 2) #
    theta_rad_v = torch.asin(dz / r).permute(0, 3, 1, 2) #
    
    # 計算用に度数法バージョンも作成
    phi_deg_v = torch.rad2deg(phi_rad_v) #
    theta_deg_v = torch.rad2deg(theta_rad_v) #

    # --- 3. UE側角度の補正計算 (B, V, N, M) ---
    # バッチの代表角度 (B, N, M) を (B, 1, N, M) に拡張してブロードキャスト
    phi_ue = batch['phi_deg'].unsqueeze(1) #
    theta_ue = batch['theta_deg'].unsqueeze(1) #
    varphi_ue = batch['varphi_deg'].unsqueeze(1) #
    eta_ue = batch['eta_deg'].unsqueeze(1) #

    # サブアレーごとのズレを UE 側の角度に反映
    # 式: 基準方位角 + (個別方位角 - 基準方位角)
    varphi_rad_v = torch.deg2rad(varphi_ue - phi_ue + phi_deg_v) #
    eta_rad_v = torch.deg2rad(eta_ue + theta_ue - theta_deg_v) #

    return phi_rad_v, theta_rad_v, varphi_rad_v, eta_rad_v

def calc_Pi_mW_batched(Pr_dBm_batch, batch, scenario='InH'):
    """
    バッチ分の各サブパス電力を一括決定し、Pi[0,0]を最大値に調整する
    Pr_dBm_batch: (B,) -> バッチ分の受信電力
    batch: rho(B,N,M), tau(B,N), Z(B,N), U_nm(B,N,M) を含むテンソル
    """
    # --- 1. 定数設定 (環境に応じた gamma) ---
    if scenario == 'InH':
        gamma_cluster = 18.2
        gamma_sp = 2.0
    else: # InF
        gamma_cluster = 16.2
        gamma_sp = 4.7

    # --- パディング（無効なクラスタ/サブパス）を除外するマスク ---
    path_mask = batch['mask'] # (B, N, M): 有効なサブパスは1, パディングは0
    cluster_mask = (path_mask.sum(dim=2) > 0).to(path_mask.dtype) # (B, N): 有効なクラスタは1

    # --- 2. クラスタ電力 P_mW の算出 (B, N) ---
    Pr_mW = 10 ** (Pr_dBm_batch / 10.0) # (B,)
    # P_dash = exp(-tau/gamma) * 10^(Z/10)  ※パディングクラスタは0にする
    P_dash = torch.exp(-batch['tau'] / gamma_cluster) * (10 ** (batch['Z'] / 10.0)) * cluster_mask # (B, N)
    P_dash_sum = torch.sum(P_dash, dim=1, keepdim=True) # (B, 1)
    P_mW = (P_dash / (P_dash_sum + 1e-15)) * Pr_mW.view(-1, 1) # (B, N)

    # --- 3. サブパス電力 Pi の算出 (B, N, M) ---
    # Pi_dash = exp(-rho/gamma) * 10^(U/10)  ※パディングサブパスは0にする
    Pi_dash = torch.exp(-batch['rho'] / gamma_sp) * (10 ** (batch['U_nm'] / 10.0)) * path_mask # (B, N, M)
    Pi_dash_sum = torch.sum(Pi_dash, dim=2, keepdim=True) # (B, N, 1)
    # 各クラスタ電力をサブパスへ分配 (B, N, M)
    Pi = (Pi_dash / (Pi_dash_sum + 1e-15)) * P_mW.unsqueeze(-1) # (B, N, M)

    # --- 4. Pi[0,0] と最大値の入れ替え処理 (バッチ全体を一括処理) ---
    # バッチごとの (N, M) 平面における最大値のインデックスを取得
    # Pi.view(B, -1) で (B, N*M) に平坦化して最大値を探す
    Pi_flat = Pi.view(Pi.size(0), -1) # (B, N*M)
    max_indices = torch.argmax(Pi_flat, dim=1) # 各バッチの最大値インデックス (B,)

    # 2次元インデックス (n, m) に戻す (B,)
    max_n = max_indices // Pi.size(2)
    max_m = max_indices % Pi.size(2)

    # Pythonループを使わずバッチ全体で Pi[0,0] <-> Pi[max_n, max_m] を入れ替える
    # (max_indices == 0 のバッチは自分自身との入れ替えになり結果は変わらない)
    batch_idx = torch.arange(Pi.size(0), device=Pi.device)
    val_00 = Pi[:, 0, 0].clone()
    val_max = Pi[batch_idx, max_n, max_m].clone()
    Pi[:, 0, 0] = val_max
    Pi[batch_idx, max_n, max_m] = val_00

    return Pi

def DFT_weight_calc_gpu(Q, device='cuda'):
    """
    QxQ素子用のDFTウェイト（辞書）をGPU上で一括計算する (Q, Q, Q, Q)
    Q: サブアレー一辺の素子数 (16)
    出力: (pa, pe, qy, qz) -> pa, peはビーム番号、qy, qzは素子番号
    """
    # 0 ～ Q-1 のインデックスを作成
    indices = torch.arange(Q, device=device, dtype=torch.float32)
    
    # 4次元のメッシュグリッドを一気に作成 (indexing="ij" で元の挙動を維持)
    # pa: ビーム水平角, pe: ビーム仰角, qy: 素子y方向, qz: 素子z方向
    pa, pe, qy, qz = torch.meshgrid(indices, indices, indices, indices, indexing="ij")
    
    # --- DFTウェイトの計算式 (1/Q * exp...) ---
    # 元の式: (1/Q) * exp(-1j*pi*qy*(-Q+2*pa+2)/Q) * exp(-1j*pi*qz*(-Q+2*pe+2)/Q)
    
    # 位相項の計算
    phase_y = -torch.pi * qy * (-Q + 2 * pa + 2) / Q
    phase_z = -torch.pi * qz * (-Q + 2 * pe + 2) / Q
    
    # 複素指数の合成 (exp(jA) * exp(jB) = exp(j(A+B)))
    # torch.complex を使って GPU 上で複素テンソルを生成
    w_DD = (1.0 / Q) * torch.exp(1j * (phase_y + phase_z))
    
    return w_DD # 形状: (Q, Q, Q, Q)

def define_b_phi_eta_batched(eta_rad_v):
    """
    バッチ分の全サブアレーにおけるUE側素子利得を計算する (B, V, N, M)
    eta_rad_v: (B, V, N, M) -> 前のステップで算出したラジアン角度
    """
    # --- 1. 定数の準備 ---
    # sqrt(3/2) をあらかじめ計算しておく
    const_factor = torch.sqrt(torch.tensor(1.5, device=eta_rad_v.device))

    # --- 2. 一括計算 (B, V, N, M) ---
    # ループを使わず、テンソル全体に対して cos を適用
    # パディング部分は cos(0)=1 になりますが、後の計算で Pi(電力)=0 が掛かるので問題ありません
    b_varphi_eta_v = const_factor * torch.cos(eta_rad_v)

    return b_varphi_eta_v

def define_a_batched(V, phi_rad_v, theta_rad_v):
    """
    バッチ対応版のアンテナ指向性計算 (B, V, N, M)
    phi_rad, theta_rad: (B, V, N, M) 既に次元が揃っている前提
    """
    device = phi_rad_v.device
    
    # --- 1. サブアレーの設置角 zeta の定義 (V,) ---
    # 0, 120, 240 度の各面 4 枚ずつ
    zeta_deg = torch.tensor([0,0,0,0, 120,120,120,120, 240,240,240,240], device=device)
    # ブロードキャスト用に (1, V, 1, 1) へ変換
    zeta = torch.deg2rad(zeta_deg).view(1, -1, 1, 1)

    # --- 2. 指向性計算 (B, V, N, M) ---
    # 方位角の差分を -pi ~ pi の範囲で算出
    diff = (phi_rad_v - zeta + torch.pi) % (2 * torch.pi) - torch.pi
    
    cos_theta = torch.cos(theta_rad_v)
    # 前面放射の計算式
    a_val = 2.282 * cos_theta * torch.sin((torch.pi / 2) * cos_theta * torch.cos(diff))
    
    # --- 3. 背面放射の処理 (Masking) ---
    # abs(diff) > pi/2 (背面) の要素を 0 に置き換える
    a = torch.where(torch.abs(diff) > (torch.pi / 2), torch.zeros_like(a_val), a_val)
    
    return a

def seeded_randn(shape, trial_indices, base_seed, device, dtype=torch.float32):
    """
    バッチの先頭次元(B)を、試行ごとに独立した乱数生成器で埋める。
    バッチサイズBやバッチ内の開始位置に依存せず、「試行の絶対インデックス
    (trial_indices[i]) + base_seed」だけでその試行の乱数列が決まるため、
    後から同じ試行番号だけを単独(B=1)で再計算しても、集計(平均)に使った
    元の実行と全く同じ乱数を再現できる。
    shape: (B, ...)  trial_indices: (B,) の絶対試行インデックス
    """
    B = shape[0]
    rest_shape = shape[1:]
    out = torch.empty(shape, device=device, dtype=dtype)
    for i in range(B):
        seed = int(base_seed) + int(trial_indices[i].item())
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        out[i] = torch.randn(rest_shape, device=device, dtype=dtype, generator=gen)
    return out

def noise_n_k_v_batched(B, V, K, device, trial_indices=None, base_seed=0):
    """
    (B, V, K) サイズの複素乱数を一括生成する
    """
    # 標準偏差 1.778e-6
    sigma = 1.778 * 1e-6

    if trial_indices is not None:
        real_part = seeded_randn((B, V, K), trial_indices, base_seed, device) * sigma
        imag_part = seeded_randn((B, V, K), trial_indices, base_seed + 1, device) * sigma
    else:
        # trial_indices未指定なら再現性を保証しない従来通りの一括生成(後方互換)
        real_part = torch.randn((B, V, K), device=device) * sigma
        imag_part = torch.randn((B, V, K), device=device) * sigma

    n_k_v = torch.complex(real_part, imag_part)
    return n_k_v

def near_Power_inc_noise_batched(V, Q, DFT_weight, complex_amp_antena, n_k_v):
    """
    ビームフォーミング、雑音加算、電力算出をバッチ一括で行う
    DFT_weight: (Q, Q, Q, Q) -> (pa, pe, qy, qz)
    complex_amp_antena: (B, V, K, Q, Q) -> (バッチ, サブアレー, 周波数, qy, qz)
    n_k_v: (B, V, K) -> 雑音
    """
    # --- 1. ビームフォーミング (DFTウェイト適用) ---
    # pqyz (ビームpa, pe, 素子qy, qz) と bvkyz (バッチ, サブアレー, 周波数, 素子qy, qz) を合成
    # qy(y) と qz(z) の次元を潰して、各ビーム (p, q) の複素振幅を出す
    # 結果形状: (B, V, Q, Q, K)
    a_near = torch.einsum('pqyz, bvkyz -> bvpqk', DFT_weight, complex_amp_antena)

    # --- 2. 雑音の加算 ---
    # n_k_v (B, V, K) を (B, V, 1, 1, K) に拡張してブロードキャスト
    a_near_dash = a_near + n_k_v.view(n_k_v.size(0), n_k_v.size(1), 1, 1, -1) #

    # --- 3. 受信電力の算出 (dBm) ---
    # 各ビーム・各周波数の電力 P = |振幅|^2
    P_sub_each_dash = torch.abs(a_near_dash) ** 2
    
    # 周波数次元 (K, dim=4) で合計して全帯域電力を出す
    # 結果形状: (B, V, Q, Q) -> 各バッチ、各サブアレーのビームごとの電力
    P_sub_dash = torch.sum(P_sub_each_dash, dim=4)
    
    # dBm変換
    P_sub_dash_dBm = 10 * torch.log10(P_sub_dash)

    return P_sub_dash_dBm

# 注水定理を実行する関数　ここだけCPUで処理する関数
def water_filling_ratio(eig_vals, Pt, P_noise, iters=200, rel_eps=0.0):
    """
    eig_vals: 固有値 λ_j
    Pt: 総送信電力
    P_noise: 雑音電力
    rel_eps: 最大固有値に対してこの相対閾値以下の固有値は、実体のない
             (信号が全く届いていない)レイヤとみなし水注水定理から除外する。
             既定は0(固有値が正でありさえすれば水注水に任せる。CPU版と同じ定義)。
             以前は1e-6だったが、λ4/λ1≈4e-7 のような弱いが実在するレイヤ(水注水で
             数%の電力が配分される)まで除外してしまい、レイヤ数がCPU版より約1少なく
             なっていた(チャネル#11, d=5m, Ssub=100λで 3.0 vs 3.9)。
             固有値が数値的にゼロの層は、水注水の式 1/α - P_noise/g で電力が0になるので
             相対閾値がなくても有効レイヤとは数えられない。

    サブアレーは3面(0°/120°/240°)構成のため、UEの位置やマルチパスの
    到来角によって実際に信号が届くサブアレー数は4/8/12と変わり得る。
    絶対値の床(旧: 1e-15)だけで判定すると、本当に信号が無い固有値まで
    「わずかに正の値」として扱われ、水注水定理が実体のないレイヤにまで
    均等に電力配分してしまう。その結果、対応するチャネル成分が構造的に
    完全ゼロの場合、後段の容量計算で 0/0 のNaNを引き起こしていた。
    最大固有値に対する相対閾値で「本当に有効な固有値か」を判定することで、
    UE位置やマルチパス構成に応じて動的に正しいレイヤ数を求める。
    """
    tol = 1e-6
    g_raw = np.asarray(eig_vals, float)
    g_max = g_raw.max() if g_raw.size > 0 else 0.0

    if g_max <= 0:
        return np.zeros_like(g_raw), 0

    valid = g_raw > (rel_eps * g_max)  # 実体のある固有値だけを対象にする
    g = np.full_like(g_raw, 1e-15)
    g[valid] = np.maximum(g_raw[valid], 1e-15)  # ゼロ割防止

    lo, hi = 1e-15, 1e12
    for _ in range(iters):
        alpha = (lo + hi) / 2.0
        # 最適電力を計算
        P = np.maximum(1/alpha - P_noise / g, 0.0)
        P[~valid] = 0.0  # 無効な固有値には電力を割り当てない
        S = P.sum()
        if abs(S - Pt) < tol:
            break
        if S > Pt:
            lo = alpha
        else:
            hi = alpha

    tol_layer = 1e-6*Pt
    Ly = int(np.count_nonzero(P > tol_layer))  # 有効レイヤ数判定

    if Ly > 0:
        P_used = P[:Ly]                     # 有効レイヤだけ取り出す
        p_ratio = P_used / P_used.sum()     # 正規化も有効レイヤ内で
    else:
        p_ratio = np.zeros_like(P)

    return p_ratio, Ly

def calc_channel_capacity_hybrid_all_data(h_use, h_true, config, water_filling_func, force_single_layer=False,
                                          trial_indices=None, base_seed=0, rx_noise=True):
    """
    h_use:  重み（SVD・注水定理）の決定に使用するチャネル [B, U, V, K]
    h_true: 実際の伝搬環境（真のチャネル） [B, U, V, K]
    config: SystemConfig インスタンス
    water_filling_func: CPU側の注水定理関数
    force_single_layer: True の場合、注水定理の結果を無視し、常に最大固有値の
                         レイヤ(Ly=1)だけに全電力を割り振る(空間多重を行わない場合の容量)。
    rx_noise: True の場合、受信側MMSE重みの計算に使う有効チャネル H_eff に雑音
              (config.noise_std / sqrt(Pt_mW)、サブキャリア・レイヤごとに独立)を加える。
              CPU版(260205_VTCFall.py の N_dash_dash_ly)と同じ。信号・干渉電力の計算
              (B_mat)には雑音を含まない真の H_eff を使う。
    trial_indices, base_seed: 指定すると、この雑音が試行の絶対インデックスで決まり、
              バッチサイズに依存せず再現できる(チャネル推定雑音と同じ方式)。

    戻り値: cap_per_trial, ly_per_trial, eig_per_trial, p_ratio_per_trial
        eig_per_trial, p_ratio_per_trial は (B, config.U) で、config.U 番目まで
        固有値・電力配分比率(サブキャリア平均)をパディングしたもの。
    """
    # このあとのSVD/MMSE/SINR計算はCPU版(numpyのfloat64)と同じ精度で行う。
    # ここで扱う行列は (B*K, U, V) 程度で小さく(巨大なのはチャネル行列を作る
    # 前段のテンソルの方)、complex128にしてもメモリ増加はごくわずかで済む一方、
    # float32では s_pow/i_pow の引き算がキャンセレーション誤差でi_powが
    # 僅かに負になりNaNを生んでいた(CPU版はfloat64のため起きていなかった)。
    h_use = h_use.to(torch.complex128)
    h_true = h_true.to(torch.complex128)

    B, U, V, K = h_use.shape
    device = config.device
    
    # 1. GPUで一括SVD [B*K, U, V]
    # バッチ次元とサブキャリア次元を統合して並列処理
    h_use_flat = h_use.permute(0, 3, 1, 2).reshape(-1, U, V)
    h_true_flat = h_true.permute(0, 3, 1, 2).reshape(-1, U, V)
    
    # 特異値 S と 右特異ベクトル Vh を一括取得
    _, S, Vh = torch.linalg.svd(h_use_flat)
    
    # 2. 特異値をCPUへ転送して注水定理を実行（ハイブリッド処理）
    S_cpu = S.detach().cpu().numpy()
    eig_vals = S_cpu ** 2 # グラム行列の固有値に対応 (B*K, U)

    # 固有値のサブキャリア平均 (B, U) を診断用に保存しておく
    eig_per_trial = eig_vals.reshape(B, K, -1).mean(axis=1)

    p_allo_list = []
    ly_list = []

    # CPUで各サブキャリアの電力配分を計算
    for ev in eig_vals:
        if force_single_layer:
            # 空間多重を行わない場合: 常に最大固有値のレイヤ(先頭、eig_valsは降順)
            # だけに全電力を割り振る
            p_ratio, ly = np.array([1.0]), 1
        else:
            p_ratio, ly = water_filling_func(ev, config.Pt_mW, config.P_noise_mW)
        p_allo_list.append(p_ratio)
        ly_list.append(ly)

    max_ly = max(ly_list) if ly_list else 0
    if max_ly == 0:
        zeros_eig = np.zeros((B, config.U))
        return np.zeros(B), np.zeros(B), zeros_eig, zeros_eig

    # 3. 結果をGPUに戻して並列計算
    p_allo_gpu = torch.zeros((B*K, max_ly), device=device, dtype=torch.float64)
    for i, p in enumerate(p_allo_list):
        if ly_list[i] > 0:
            p_allo_gpu[i, :ly_list[i]] = torch.tensor(p, device=device)

    # 電力配分比率のサブキャリア平均 (B, U) も診断用に保存しておく(config.U幅にパディング)
    p_ratio_per_trial = np.zeros((B, config.U))
    p_allo_cpu = p_allo_gpu.detach().cpu().numpy().reshape(B, K, max_ly).mean(axis=1)
    p_ratio_per_trial[:, :max_ly] = p_allo_cpu
    
    # 送信ウェイト Te_H: 右特異ベクトルの複素共役転置から有効分を抽出
    # ※ PyTorchのバージョンにより、Vh.mch() または Vh.conj().transpose(-2, -1) を使用
    Te_H = Vh.conj().transpose(-2, -1)[:, :, :max_ly]
    
    # 有効チャネル H_eff = H_true * Te_H
    h_eff = torch.bmm(h_true_flat, Te_H)
    
    # 電力行列 A の適用 (実数のまま作ると後段のtorch.bmmが複素数と型不一致でエラーになるため複素数化)
    A = torch.sqrt(torch.tensor(config.Pt_mW, device=device)) * torch.diag_embed(torch.sqrt(p_allo_gpu))
    A = A.to(h_eff.dtype)
    
    # 4. 受信側 MMSE 重みの算出 (B*K個を一気に計算)
    gamma0 = config.Pt_mW / config.P_noise_mW

    # 各行(サブキャリア×試行)の本当のレイヤ数 ly_list[row] は、バッチ全体の max_ly より
    # 小さいことがある。余った(パディング)レイヤを MMSE の設計に含めてしまうと、存在しない
    # ストリームを干渉として抑圧しようとして有効レイヤの利得が下がり、結果がバッチの
    # 組み合わせ(max_ly)に依存してしまう(B=1とB=20で容量が約0.2 bps/Hz違った)。
    # CPU版は各行で有効な Ly 列だけを使うので、それと同じになるようパディング列を
    # ゼロにする。パディング分の対角は1にして、逆行列をブロック対角に保つ。
    ly_tensor = torch.tensor(ly_list, device=device)  # (B*K,)
    layer_idx = torch.arange(max_ly, device=device).view(1, -1)  # (1, max_ly)
    layer_valid = layer_idx < ly_tensor.view(-1, 1)  # (B*K, max_ly)

    # 受信側が持つ有効チャネルの推定値(CPU版の H_eff = H_tru@Te_H + N_dash_dash_ly/sqrt(Pt))。
    # MMSE重みはこの雑音入りの推定値から作り、信号・干渉電力の計算(B_mat)は真の h_eff で行う。
    h_eff_rx = h_eff
    if rx_noise:
        # レイヤ数の最大値(max_ly)はバッチの組み合わせで変わるので、乱数は常に固定形状 (B, K, U, U) で
        # 生成してから先頭 max_ly 列を切り出す(試行の乱数列がバッチ構成に依存しないようにする)。
        n_shape = (B, K, U, U)
        if trial_indices is not None:
            n_re = seeded_randn(n_shape, trial_indices, base_seed + 3_000_000, device, torch.float64)
            n_im = seeded_randn(n_shape, trial_indices, base_seed + 3_000_001, device, torch.float64)
        else:
            n_re = torch.randn(n_shape, device=device, dtype=torch.float64)
            n_im = torch.randn(n_shape, device=device, dtype=torch.float64)
        n_eff = torch.complex(n_re, n_im).reshape(B * K, U, U)[:, :, :max_ly]
        h_eff_rx = h_eff + n_eff * (config.noise_std / math.sqrt(config.Pt_mW))

    h_eff_rx = h_eff_rx * layer_valid.unsqueeze(1)  # パディング列をゼロに (B*K, U, max_ly)
    # 有効レイヤの注水電力比 p'_i を反映し、対角に 1 / (gamma0 * p'_i) を加える。
    # まずパディングの電力比0を1に置き換え、逆数計算時のゼロ除算を避ける。
    safe_power_ratio = torch.where(layer_valid, p_allo_gpu, torch.ones_like(p_allo_gpu))
    reg = torch.where(layer_valid, 1.0 / (gamma0 * safe_power_ratio),
                      torch.ones_like(safe_power_ratio))  # (B*K, max_ly)
    h_eff_h = h_eff_rx.conj().transpose(-2, -1)
    inv_term = torch.linalg.inv(torch.bmm(h_eff_h, h_eff_rx) + torch.diag_embed(reg).to(h_eff_rx.dtype))
    W_MMSE = torch.bmm(inv_term, h_eff_h).transpose(-2, -1)
    
    # 5. SINR計算
    # W_MMSE = (逆行列 @ h_eff_h).transpose(-2,-1) は既に正しいMMSE行列Mの転置(M.T)。
    # CPU版(260205_VTCFall.py)は B = Wr.T @ H_tru @ Te_H @ A (共役なしのWr.T=M)を使っているが、
    # ここでは誤って更に共役を取っており(conj(M)を使ってしまい)、合成後の信号利得が
    # 本来と異なる値になり容量が過小評価されていた。
    B_mat = torch.bmm(torch.bmm(W_MMSE.transpose(-2, -1), h_eff), A)
    
    s_pow = torch.abs(torch.diagonal(B_mat, dim1=-2, dim2=-1))**2
    total_pow = torch.sum(torch.abs(B_mat)**2, dim=-1)
    # i_pow(干渉電力)は物理的に0以上のはずだが、浮動小数点の引き算誤差で
    # ごくわずかに負になることがあり、P_noise_mWが極小のため log2() の分母が
    # 負になってNaNを生む原因になっていた。0未満にならないようclampする。
    i_pow = torch.clamp(total_pow - s_pow, min=0.0)
    n_pow = config.P_noise_mW * torch.sum(torch.abs(W_MMSE)**2, dim=-2)
    
    # --- 全データ集計処理 ---
    # 各サブキャリア・各レイヤの容量算出
    c_ly = torch.log2(s_pow / (i_pow + n_pow) + 1.0)

    # 各行(サブキャリア×試行)ごとの本当のレイヤ数 ly_list[row] は、バッチ全体の
    # max_ly より小さいことがある。その差分のレイヤは A(電力配分)が0のパディング
    # スロットで、s_pow=i_pow=n_pow が全て0になり得るため 0/0 のNaNを生むことがある。
    # そのレイヤが本当にそのサブキャリアで有効かどうかで明示的にマスクし、
    # パディング分は(内部の計算がNaNだろうと)容量0として扱う。
    # (layer_valid は MMSE の設計の前に計算済み)
    c_ly = torch.where(layer_valid, c_ly, torch.zeros_like(c_ly))

    c_subcarrier = torch.sum(torch.real(c_ly), dim=1)

    # 形状を [B, K] に戻す
    c_trials_k = c_subcarrier.view(B, K)
    ly_trials_k = torch.tensor(ly_list, device=device).view(B, K).float()
    
    # 各試行における全サブキャリアの平均値を算出
    cap_per_trial = torch.mean(c_trials_k, dim=1).cpu().numpy()
    ly_per_trial = torch.mean(ly_trials_k, dim=1).cpu().numpy()

    return cap_per_trial, ly_per_trial, eig_per_trial, p_ratio_per_trial

# シミュレーションの大筋のcore部分
def simulation_core_channelcalculation_gpu(base_batch, d, Ssub_lam, scenario, B, config: SystemConfig,
                                            subarray_v_qy_qz=None, DFT_weights=None,
                                            trial_indices=None, base_seed=0):
    """
    config (SystemConfig): システムパラメータの塊
    d (float): 通信距離
    Ssub_lam (float): サブアレー間隔 (ラムダ単位)
    subarray_v_qy_qz: 事前計算済みのサブアレー座標 (V,Q,Q,3)。Ssub_lam ごとに固定なので、
                       同じ Ssub_lam でバッチを回す場合は呼び出し側で1回だけ計算して使い回すと効率的。
                       未指定なら関数内で毎回計算する(後方互換)。
    DFT_weights: 事前計算済みのDFTウェイト (Q,Q,Q,Q)。d/Ssub_lam/batchに依存しないため、
                 呼び出し側でループの外で1回だけ計算して使い回すと効率的。
                 未指定なら関数内で毎回計算する(後方互換)。
    trial_indices: (B,) の各試行の絶対インデックス。指定すると、雑音生成が
                    バッチサイズに依存せず試行ごとに再現可能になる(base_seedと合わせて、
                    後から同じ試行番号だけをB=1で再計算しても同じ乱数になる)。
                    未指定なら従来通り再現性なしで一括生成する。
    base_seed: trial_indicesと組み合わせて使う乱数シードのベース値。
    """
    # configからパラメータを抽出
    device = config.device
    Q, V, U, K = config.Q, config.V, config.U, config.K
    f_GHz = config.f_GHz.to(device)
    lam = config.lam # propertyにより自動計算

    path_mask = base_batch['mask'].unsqueeze(1) # (B, 1, N, M)
    lam_cen = config.lam_cen

    # --- 物理座標・角度計算 ---
    eta_dir = np.degrees(np.arcsin(1 / d))
    theta_dir = -eta_dir
    delta_EOD = theta_dir - base_batch['theta_nd_00']
    delta_EOA = eta_dir - base_batch['eta_nd_00']
    theta_deg = base_batch['theta_nd_deg'] + delta_EOD[:, None, None]
    eta_deg = base_batch['eta_nd_deg'] + delta_EOA[:, None, None]
    
    theta_rad = torch.deg2rad(theta_deg)
    eta_rad = torch.deg2rad(eta_deg)
    phi_rad = torch.deg2rad(base_batch['phi_deg'])
    varphi_rad = torch.deg2rad(base_batch['varphi_deg'])

    # --- パイロット信号送受信 ---
    Pu_mW = 10 ** (config.Pu_dBm / 10)
    num_carriers = f_GHz.size(0)
    
    # 各種バッチ計算関数の呼び出し (ch_func等は定義済みとする)
    lam_cen_t = torch.tensor(lam_cen, device=device, dtype=torch.float32)
    # CPU版(260205_VTCFall.py)は Pt_dBm に config.Pu_dBm(UEの実際の送信電力)を渡しているが、
    # ここでは関数のデフォルト値 10 のまま固定されており、config.Pu_dBm(=30dBm)が
    # 一度も使われていなかった。20dBの差(=100倍)がPi_mW以降すべてに伝播していた。
    Pr_dBm = calc_Pr_batched(lam_cen_t, d, base_batch['chi'], scenario, Pt_dBm=config.Pu_dBm, do=1.0)
    t_nm = abs_timedelays_batched(d, base_batch)
    R, MUE_coordinate = Mirror_UE_positions_batched(d, base_batch, theta_rad, phi_rad)
    if subarray_v_qy_qz is None:
        subarray_v_qy_qz = calc_anntena_xyz_Ssub_gpu(lam_cen, V, Q, Ssub_lam, device=device)
    r_mnv0qyqz = distance_to_eachanntena_batched(MUE_coordinate, subarray_v_qy_qz)
    tau_mnv0qyqz = r_mnv0qyqz / 0.3
    # calc_all_angles_batched は batch['theta_deg']/batch['eta_deg'] を参照するが、
    # base_batch にあるのは補正前の 'theta_nd_deg'/'eta_nd_deg' のみ。
    # d に応じて補正済みの theta_deg/eta_deg(上で計算済み)を使わせるため上書きして渡す。
    angle_batch = dict(base_batch)
    angle_batch['theta_deg'] = theta_deg
    angle_batch['eta_deg'] = eta_deg
    phi_rad_v, theta_rad_v, varphi_rad_v, eta_rad_v = calc_all_angles_batched(angle_batch, MUE_coordinate, subarray_v_qy_qz)

    Pi_mW = calc_Pi_mW_batched(Pr_dBm, base_batch, scenario=scenario)
    Pi_mW_per_carrier = Pi_mW / num_carriers

    if DFT_weights is None:
        DFT_weights = DFT_weight_calc_gpu(Q, device=device)
    b_varphi_eta_v = define_b_phi_eta_batched(eta_rad_v)
    Amp_per_carrier = torch.sqrt(Pi_mW_per_carrier)
    a_phi_theta_v = define_a_batched(V, phi_rad_v, theta_rad_v)

    # 複素振幅合成
    beta_rad = base_batch['beta_rad']
    pilot_signal = Amp_per_carrier.unsqueeze(1) * torch.exp(1j * beta_rad).unsqueeze(1) * b_varphi_eta_v * a_phi_theta_v * path_mask

    # --- チャネル行列算出の準備 (サブキャリアに依存しない部分) ---
    Amp_digital = torch.sqrt(Pi_mW) / torch.sqrt(torch.tensor(Pu_mW, device=device))
    a_MUE_vnm = Amp_digital.unsqueeze(1) * torch.exp(1j * beta_rad).unsqueeze(1) * b_varphi_eta_v * path_mask
    u_idx = torch.arange(U, device=device).float()
    c_val = torch.cos(eta_rad_v) * torch.sin(varphi_rad_v)
    ue_phase = torch.exp(-1j * torch.pi * u_idx.view(1, 1, 1, 1, -1) * c_val.unsqueeze(-1))

    # phase_term は (B,N,M,V,Q,Q,K) という巨大テンソルで、Kをまとめて展開すると
    # (掛け算の中間結果 + exp()の出力)で瞬間的に2倍のメモリを要求しGPUメモリが足りなくなる。
    # サブキャリアをチャンクに分けて計算し、最後にK軸で結合することでピークメモリを抑える。
    K_CHUNK = 50
    complex_Amp_antena_chunks = []
    a_uvkqyqz_chunks = []
    for k_start in range(0, num_carriers, K_CHUNK):
        k_end = min(k_start + K_CHUNK, num_carriers)
        f_GHz_chunk = f_GHz[k_start:k_end]
        phase_term_chunk = torch.exp(-2j * torch.pi * f_GHz_chunk.view(1, 1, 1, 1, 1, 1, -1) * tau_mnv0qyqz.unsqueeze(-1))
        complex_Amp_antena_chunks.append(torch.einsum('bvnm, bnmvyzk -> bvkyz', pilot_signal, phase_term_chunk))
        a_uvkqyqz_chunks.append(torch.einsum('bvnm, bvnm, bvnmu, bnmvyzk -> buvkyz', a_MUE_vnm, a_phi_theta_v, ue_phase, phase_term_chunk))
        del phase_term_chunk

    complex_Amp_antena = torch.cat(complex_Amp_antena_chunks, dim=2)  # (B,V,K,Q,Q)
    a_uvkqyqz = torch.cat(a_uvkqyqz_chunks, dim=3)  # (B,U,V,K,Q,Q)
    del complex_Amp_antena_chunks, a_uvkqyqz_chunks

    # 雑音とビーム割当
    n_k_v = noise_n_k_v_batched(B, V, num_carriers, device, trial_indices=trial_indices, base_seed=base_seed)
    P_sub_dash_dBm = near_Power_inc_noise_batched(V, Q, DFT_weights, complex_Amp_antena, n_k_v)

    # ビーム選択ロジック
    threshold_dBm = -73
    P_max_per_sub, flat_beam_idx = torch.max(P_sub_dash_dBm.view(B, V, -1), dim=2)
    best_pa, best_pe = flat_beam_idx // Q, flat_beam_idx % Q
    active_mask = (P_max_per_sub > threshold_dBm).view(B, 1, V, 1)
    # 試行ごとに実際にビームが割り当てられた(閾値を超えた)サブアレー数 V'
    num_active_v = active_mask.view(B, V).sum(dim=1)

    w_DD_selected = DFT_weights[best_pa, best_pe]
    h_uvk = torch.einsum('bvyz, buvkyz -> buvk', w_DD_selected, a_uvkqyqz)

    # 真のチャネル
    h_uvk_tru = h_uvk * active_mask

    # Pilot estimation: Hadamard transmit/despread, or legacy sequential averaging.
    # Pu is per-element power for the original single-antenna pilot.
    # Normalize receiver noise by sqrt(Pu/K) before pilot processing.
    # Hadamard per_antenna keeps that power on every element (total U*Pu).
    # Hadamard total splits Pu among U elements; beam search is unchanged.
    sigma_dash_base = config.noise_std
    Pu_mW_per_carrer = Pu_mW / num_carriers
    sigma_dash = sigma_dash_base / (Pu_mW_per_carrer ** 0.5)

    # --- 雑音低減 その2: 遅延領域でのゼロマスキング ---
    # f_GHz はGHz単位の値なので、Hz単位に変換してからdtを計算する必要がある。
    # 変換を忘れると dt が1e9倍大きくなり、100e-9/dt が実質0になって
    # L_idx=0 → マスクが配列全体([0:2K])を丸ごとゼロにしてしまい、
    # h_est(推定チャネル)が常に完全にゼロになってしまっていた。
    df = (f_GHz[1] - f_GHz[0]).item() * 1e9  # GHz → Hz
    dt = 1.0 / (2 * K * df) # 2Kポイントなので分母は2K
    L_idx = int(round(100e-9 / dt))
    t_nm_min = t_nm[:, 0, 0].view(B, 1, 1, 1)

    def _estimate_and_denoise(sigma, seed_offset, hadamard=False):
        # For Hadamard, independent noise samples are indexed by pilot time,
        # then despread explicitly. For legacy averaging, sigma already includes
        # 1/sqrt(repetitions). Both paths use the same delay-domain mask.
        if trial_indices is not None:
            real = seeded_randn((B, U, V, K), trial_indices, base_seed + seed_offset, device) * sigma
            imag = seeded_randn((B, U, V, K), trial_indices, base_seed + seed_offset + 1, device) * sigma
            n = torch.complex(real, imag)
        else:
            n = torch.complex(torch.randn((B, U, V, K), device=device), torch.randn((B, U, V, K), device=device)) * sigma
        if hadamard:
            h_est_raw = estimate_hadamard_channel(h_uvk_tru, n, config.pilot_power_mode) * active_mask
        else:
            h_est_raw = (h_uvk_tru + n) * active_mask
        h_est_corrected = h_est_raw * torch.exp(1j * 2 * torch.pi * f_GHz.view(1, 1, 1, -1) * t_nm_min)
        h_rev = torch.flip(h_est_corrected, dims=[-1])
        h_2k = torch.cat([h_est_corrected, h_rev], dim=-1)
        h_tau_2k = torch.fft.ifft(h_2k, dim=-1)
        h_tau_2k_masked = h_tau_2k.clone()
        h_tau_2k_masked[..., L_idx : 2*K - L_idx] = 0  # 100〜1900nsをマスク(0〜100ns と 1900〜2000ns は残す)
        h_denoised = torch.fft.fft(h_tau_2k_masked, dim=-1)[..., :K]
        return h_denoised, h_est_raw

    if config.pilot_method == "hadamard":
        h_w_denoised, _ = _estimate_and_denoise(sigma_dash, seed_offset=1_000_000, hadamard=True)
    elif config.pilot_method == "sequential_average":
        if not isinstance(config.pilot_repetitions, int) or config.pilot_repetitions < 1:
            raise ValueError("pilot_repetitions must be a positive integer")
        h_w_denoised, _ = _estimate_and_denoise(
            sigma_dash / math.sqrt(config.pilot_repetitions), seed_offset=1_000_000)
    else:
        raise ValueError("Unknown pilot_method")
    # 単発・平均化なし。デノイズ後(Before比較用)と、デノイズも一切していない生のもの両方を保持する
    h_w_denoised_single, h_est_single_raw = _estimate_and_denoise(sigma_dash, seed_offset=2_000_000)

    return h_uvk_tru, h_w_denoised, num_active_v, h_w_denoised_single, h_est_single_raw, best_pa, best_pe
