# 260927_capacity_d_ssub_sweep_gpu.py
# 通信距離d・サブアレー間隔Ssubをスイープし、真のチャネル/推定チャネルの
# 水注水定理容量をGPUで一括計算する(Sub-THz帯MIMO容量特性評価用)
import os
import numpy as np
import Channel_function_gpu as ch_func
import Channel_functions as channel
import pandas as pd
import torch
import time
from pathlib import Path
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 元データ・rectデータの置き場所 (260401_convert_rect.py と同じ場所を使うこと)。
# 環境変数 MIMO_SIM_DATA_DIR が設定されていればそこを、無ければこのスクリプトと
# 同じディレクトリ(リポジトリ直下)を使う。Windows開発機とLinux実行機など、
# マシンによってデータの置き場所が違っても環境変数だけで切り替えられるようにするため。
DATA_DIR = Path(os.environ.get("MIMO_SIM_DATA_DIR", Path(__file__).resolve().parent))

#ベースデータからバッチサイズ分データ取得し、GPUへ転送する関数
def get_batch_data(base_all, start_idx, b_size, device):
    end_idx = start_idx + b_size
    batch = {}

    # 辞書のキー名に合わせて修正
    batch['chi'] = torch.tensor(base_all['chi'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['N']   = torch.tensor(base_all['N_actual'][start_idx:end_idx], device=device, dtype=torch.long) # N -> N_actual
    batch['Z']   = torch.tensor(base_all['Z'][start_idx:end_idx], device=device, dtype=torch.float32)

    # パディング用マスクを取得 (B, N, M)
    batch['mask'] = torch.tensor(base_all['mask'][start_idx:end_idx], device=device, dtype=torch.float32)

    # 角度データ (B, N, M)
    batch['theta_nd_deg'] = torch.tensor(base_all['theta_ND_deg'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['eta_nd_deg']   = torch.tensor(base_all['eta_ND_deg'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['phi_deg']      = torch.tensor(base_all['phi_deg'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['varphi_deg']   = torch.tensor(base_all['varphi_deg'][start_idx:end_idx], device=device, dtype=torch.float32)

    batch['beta_rad']     = torch.tensor(base_all['beta'][start_idx:end_idx], device=device, dtype=torch.float32) # beta -> beta_rad
    batch['tau']          = torch.tensor(base_all['tau'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['rho']          = torch.tensor(base_all['rho'][start_idx:end_idx], device=device, dtype=torch.float32)
    batch['U_nm']         = torch.tensor(base_all['U_nm'][start_idx:end_idx], device=device, dtype=torch.float32)

    # 基準角度
    batch['theta_nd_00'] = batch['theta_nd_deg'][:, 0, 0]
    batch['eta_nd_00']   = batch['eta_nd_deg'][:, 0, 0]

    # --- マスク整合性チェック ---
    # mask==0(パディング)の場所は必ず0埋めされている、という前提に
    # calc_Pi_mW_batched 等の下流の計算が依存している。
    # データ形式が変わるなどして前提が崩れていたら、ここで早期にエラーにする。
    subpath_keys = ['theta_nd_deg', 'eta_nd_deg', 'phi_deg', 'varphi_deg', 'beta_rad', 'rho', 'U_nm']
    invalid_path = batch['mask'] == 0
    for key in subpath_keys:
        if torch.any(batch[key][invalid_path] != 0):
            raise ValueError(
                f"batch['{key}'] はマスク外(パディング)のはずの箇所に非ゼロの値を含んでいます。"
                f"base_all のデータ形式を確認してください。"
            )

    invalid_cluster = batch['mask'].sum(dim=2) == 0 # (B, N): 有効なサブパスが1つも無いクラスタ
    for key in ['tau', 'Z']:
        if torch.any(batch[key][invalid_cluster] != 0):
            raise ValueError(
                f"batch['{key}'] はマスク外(パディング)のはずのクラスタに非ゼロの値を含んでいます。"
                f"base_all のデータ形式を確認してください。"
            )

    return batch

def run_data_acquisition(scenario, d_values, Ssub_list, total_trials, B):
    # デバイスとシステム設定の初期化
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ch_func.SystemConfig(device=device)
    print(f"MMSE weight model: {ch_func.MMSE_WEIGHT_MODEL}", flush=True)
    pilot_total_mW = 10 ** (config.Pu_dBm / 10)
    pilot_active_antennas = config.U if config.pilot_method == "hadamard" else 1
    if config.pilot_method == "hadamard" and config.pilot_power_mode == "per_antenna":
        pilot_total_mW *= config.U
    pilot_per_antenna_mW = pilot_total_mW / pilot_active_antennas
    print(f"Pilot: {config.pilot_method}, power_mode={config.pilot_power_mode}, "
          f"total={pilot_total_mW:g} mW ({10 * np.log10(pilot_total_mW):g} dBm), "
          f"per active antenna={pilot_per_antenna_mW:g} mW")

    # DFTウェイトは d/Ssub/batch に依存しないため、全ループの外で1回だけ計算して使い回す
    DFT_weights = ch_func.DFT_weight_calc_gpu(config.Q, device=device)

    # 乱数シードのベース値(CPU版のbase_seed=9と合わせている)。試行の絶対インデックスと
    # 組み合わせることで、後から同じ試行番号だけをB=1で単独計算しても、この一括実行と
    # 全く同じ乱数(パイロット雑音・チャネル推定雑音)を再現できる。
    base_seed = 9

    # チャネル種別: 0=真のチャネル, 1=推定(同相加算+遅延デノイズ、最終手法),
    #              2=推定(単発・遅延デノイズのみ), 3=推定(単発・デノイズなし、生)
    N_TYPES = 4
    TYPE_LABELS = ["true", "est_avg_denoised", "est_single_denoised", "est_single_raw"]
    if config.pilot_method == "hadamard":
        TYPE_LABELS[1] = "est_hadamard_denoised"

    for scenario in scenarios:
        print(f"=== Starting Scenario: {scenario} ===")
        # ベースデータのロード (あらかじめ用意されたNYUSIM出力)
        source_file = DATA_DIR / f"Base_{scenario}.npy"
        rect_file = DATA_DIR / f"Base_{scenario}_rect.npy"
        # rectデータが元データより古い(=reshape_to_rectの再実行忘れ)場合はここで気づけるようにする
        channel.ensure_rect_data_fresh(source_file, rect_file)
        base_all = np.load(rect_file, allow_pickle=True).item()

        # 結果格納用配列
        # capacity: (d, Ssub, Trial, Type, Mode)  Mode: 0=空間多重あり, 1=空間多重なし(単一レイヤ)
        all_cap = np.zeros((len(d_values), len(Ssub_list), total_trials, N_TYPES, 2))
        # layers/eig/p_ratio は空間多重ありの場合のみ意味を持つ(単一レイヤは常にLy=1で自明なため)
        all_ly      = np.zeros((len(d_values), len(Ssub_list), total_trials, N_TYPES))
        all_eig     = np.zeros((len(d_values), len(Ssub_list), total_trials, N_TYPES, config.U))
        all_pratio  = np.zeros((len(d_values), len(Ssub_list), total_trials, N_TYPES, config.U))
        # 実際にビームが割り当てられたサブアレー数 V' (d, Ssub, Trial)。
        # Ly(選ばれたレイヤ数)がこれを上回っていないか比較するための診断用データ。
        all_active_v = np.zeros((len(d_values), len(Ssub_list), total_trials))
        # ビーム割り当て結果 (d, Ssub, Trial, V): 各サブアレーが選んだビーム番号(pa, pe)
        all_beam_pa = np.zeros((len(d_values), len(Ssub_list), total_trials, config.V), dtype=np.int64)
        all_beam_pe = np.zeros((len(d_values), len(Ssub_list), total_trials, config.V), dtype=np.int64)

        # ファイル名に試行数とタイムスタンプを含め、設定を変えて再実行した際に
        # 過去の結果を気づかず上書きしてしまわないようにする(ループ開始前に1回だけ決める)
        timestamp = time.strftime("%y%m%d_%H%M%S")
        filename = f"Results_{scenario}_{total_trials}trials_{timestamp}.npz"

        start_time = time.time()

        for d_idx, d in enumerate(d_values):
            for ssub_idx, Ssub in enumerate(Ssub_list):
                print(f"Running: d={d}m, Ssub={Ssub}λ ...", end=" ", flush=True)

                # サブアレー座標は Ssub にのみ依存するため、Ssub ごとに1回だけ計算して使い回す
                subarray_v_qy_qz = ch_func.calc_anntena_xyz_Ssub_gpu(
                    config.lam_cen, config.V, config.Q, Ssub, device=device
                )

                # total_trials 例を B 個ずつのバッチで回す
                for s_idx in range(0, total_trials, B):
                    # データ抽出
                    batch = get_batch_data(base_all, s_idx, B, device)
                    # total_trials が B で割り切れない場合、最後のバッチは B 個に満たない。
                    # その実際のサイズを使う (固定の B を使うと形状不一致でクラッシュする)
                    actual_b = batch['chi'].shape[0]
                    trial_indices = torch.arange(s_idx, s_idx + actual_b, device=device)

                    # 1. GPUでチャネル行列計算
                    h_tru, h_est, num_active_v, h_est_single, h_est_single_raw, best_pa, best_pe = \
                        ch_func.simulation_core_channelcalculation_gpu(
                            batch, d, Ssub, scenario, actual_b, config,
                            subarray_v_qy_qz=subarray_v_qy_qz, DFT_weights=DFT_weights,
                            trial_indices=trial_indices, base_seed=base_seed
                        )

                    channels_by_type = [h_tru, h_est, h_est_single, h_est_single_raw]

                    # 2. チャネル容量計算(空間多重あり・なしの両方、4種類のチャネルそれぞれ)
                    for t_idx, h_use_t in enumerate(channels_by_type):
                        # 受信側MMSEの雑音も試行インデックスで固定する(4種のチャネル・多重/単一で同じ雑音を共有)
                        cap_m, ly_m, eig_m, pratio_m = ch_func.calc_channel_capacity_hybrid_all_data(
                            h_use_t, h_tru, config, ch_func.water_filling_ratio,
                            trial_indices=trial_indices, base_seed=base_seed
                        )
                        cap_s, _, _, _ = ch_func.calc_channel_capacity_hybrid_all_data(
                            h_use_t, h_tru, config, ch_func.water_filling_ratio, force_single_layer=True,
                            trial_indices=trial_indices, base_seed=base_seed
                        )
                        all_cap[d_idx, ssub_idx, s_idx:s_idx+actual_b, t_idx, 0] = cap_m
                        all_cap[d_idx, ssub_idx, s_idx:s_idx+actual_b, t_idx, 1] = cap_s
                        all_ly[d_idx, ssub_idx, s_idx:s_idx+actual_b, t_idx] = ly_m
                        all_eig[d_idx, ssub_idx, s_idx:s_idx+actual_b, t_idx, :] = eig_m
                        all_pratio[d_idx, ssub_idx, s_idx:s_idx+actual_b, t_idx, :] = pratio_m

                    all_active_v[d_idx, ssub_idx, s_idx:s_idx+actual_b] = num_active_v.cpu().numpy()
                    all_beam_pa[d_idx, ssub_idx, s_idx:s_idx+actual_b, :] = best_pa.cpu().numpy()
                    all_beam_pe[d_idx, ssub_idx, s_idx:s_idx+actual_b, :] = best_pe.cpu().numpy()

                print("Done.")

                # 1パターン(d, Ssub)終わるごとに毎回保存する。長時間の実行中に何かの
                # 拍子に中断しても、それまでの進捗を失わないようにするため。
                np.savez(filename,
                        capacity=all_cap,
                        layers=all_ly,
                        eigenvalues=all_eig,
                        power_ratio=all_pratio,
                        active_v=all_active_v,
                        beam_pa=all_beam_pa,
                        beam_pe=all_beam_pe,
                        type_labels=TYPE_LABELS,
                        pilot_method=config.pilot_method,
                        pilot_power_mode=config.pilot_power_mode,
                        pilot_repetitions=config.pilot_repetitions if config.pilot_method == "sequential_average" else 1,
                        pilot_slots=config.U if config.pilot_method == "hadamard" else config.U * config.pilot_repetitions,
                        Pu_dBm=config.Pu_dBm,
                        mmse_weight_model=ch_func.MMSE_WEIGHT_MODEL,
                        pilot_total_mW=pilot_total_mW,
                        pilot_per_antenna_mW=pilot_per_antenna_mW,
                        pilot_active_antennas=pilot_active_antennas,
                        pilot_total_dBm=config.Pu_dBm + (10 * np.log10(config.U) if config.pilot_method == "hadamard" and config.pilot_power_mode == "per_antenna" else 0),
                        base_seed=base_seed,
                        d=d_values,
                        Ssub=Ssub_list,
                        total_trials=total_trials,
                        B=B,
                        d_idx_done=d_idx,
                        ssub_idx_done=ssub_idx)

        end_time = time.time()
        print(f"=== {scenario} Finished. Total Time: {end_time - start_time:.2f}s ===")
        print(f"Saved to {filename}")


###############################################################
scenario = "InH"

# シミュレーション条件
scenarios = ['InF']  # 'InH' なども追加可能
d_values = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]  # 通信距離 (m)
Ssub_list = [0, 50, 100]         # サブアレー間隔 (λ)
total_trials = 1000              # 総試行数
B = 2                          # バッチサイズ (GPUメモリに合わせて調整)

if __name__ == "__main__":
    run_data_acquisition(scenario, d_values, Ssub_list, total_trials, B)
################################################################





