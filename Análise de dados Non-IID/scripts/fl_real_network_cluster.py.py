#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================
PARTE 2: ARQUITETURA CLIENTE-SERVIDOR FEDERADA REAL VIA SOCKETS TCP/IP
Arquivo: fl_real_network_cluster.py
Escopo: Aprendizado Federado Distribuído Real (CIC-IDS2017 + CSE-CIC-IDS2018)
=========================================================================================
Por que este módulo eleva o nível de Engenharia e Pesquisa do projeto?
Diferentemente de simulações em memória (onde clientes rodam num único processo), este
sistema implementa uma arquitetura Cliente-Servidor real baseada em sockets TCP/IP
com protocolo de framing binário (Length-Prefixed Tensor Serialization):

  1. Processo Servidor Central (`--role server`):
     - Abre um socket TCP real (padrão `0.0.0.0:9095`) e aguarda conexões de clientes.
     - Serializa o `state_dict` global em binário comprimido e transmite pela rede.
     - Recebe os pacotes binários de atualização de pesos dos K clientes conectados,
       contabilizando exatamente os Megabytes (MB) trafegados (Upload/Download) e a
       latência de comunicação por rodada.
     - Agrega os pesos via FedAvg ou FedProx e executa no servidor o Motor Híbrido
       de Reconhecimento de Padrões (k-NN Euclidiano e Mahalanobis Ledoit-Wolf sobre
       os Deep Embeddings R^64).

  2. Processos Clientes Independentes (`--role client --client_id k`):
     - Cada cliente roda em seu próprio processo de sistema operacional isolado
       (podendo rodar em máquinas/containers distintos na rede local ou via orquestrador).
     - Conecta ao IP e Porta do servidor via TCP/IP, baixa os pesos globais da rodada,
       treina localmente sobre seu silo privado (ex: Silo 2017 ou Silo 2018) com
       regularização proximal e envia os tensores atualizados de volta pela rede.

  3. Modo Orquestrador Automático (`--role cluster`):
     - Ideal para rodar com 1 clique no Google Colab ou no seu PC: inicia o processo
       Servidor em background, dispara K processos Clientes reais via `subprocess`
       conectando em `127.0.0.1:9095`, coleta toda a telemetria de rede e gera a
       Figura 7 (`fig7_network_bandwidth_and_latency.png`) e o log de telemetria CSV!
=========================================================================================
"""

import os
import sys
import io
import time
import json
import struct
import socket
import subprocess
import argparse
import warnings
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, balanced_accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import importlib.util


def load_v2_module():
    candidates = [
        "federated_ids_pattern_recognition-v2.py",
        "federated_ids_pattern_recognition-v2_2.py",
        "federated_ids_pattern_recognition.py",
    ]
    for path in candidates:
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("fed_v2", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["fed_v2"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(
        "Arquivo base 'federated_ids_pattern_recognition-v2.py' não encontrado no diretório."
    )


# =========================================================================================
# 1. PROTOCOLO DE REDE BINÁRIO TCP/IP (LENGTH-PREFIXED TENSOR FRAMING)
# =========================================================================================

def serialize_payload(payload_dict: Dict[str, Any]) -> bytes:
    """Serializa dicionário contendo tensores PyTorch e metadados em buffer binário."""
    buffer = io.BytesIO()
    torch.save(payload_dict, buffer)
    return buffer.getvalue()


def deserialize_payload(raw_bytes: bytes) -> Dict[str, Any]:
    """Reconstrói dicionário de tensores e metadados a partir de bytes recebidos na rede."""
    buffer = io.BytesIO(raw_bytes)
    return torch.load(buffer, map_location="cpu", weights_only=False)


def send_framed_msg(sock: socket.socket, payload_dict: Dict[str, Any]) -> int:
    """
    Envia uma mensagem precedida por um cabeçalho de 8 bytes (uint64 big-endian)
    indicando o tamanho exato do payload binário. Retorna o total de bytes enviados.
    """
    raw_bytes = serialize_payload(payload_dict)
    header = struct.pack(">Q", len(raw_bytes))
    sock.sendall(header + raw_bytes)
    return len(header) + len(raw_bytes)


def recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    """Lê exatamente `num_bytes` do stream TCP lidando com fragmentação de pacotes."""
    chunks = []
    bytes_recd = 0
    while bytes_recd < num_bytes:
        chunk = sock.recv(min(num_bytes - bytes_recd, 65536))
        if not chunk:
            raise ConnectionError("Conexão TCP encerrada prematuramente pelo par remoto.")
        chunks.append(chunk)
        bytes_recd += len(chunk)
    return b"".join(chunks)


def recv_framed_msg(sock: socket.socket) -> Tuple[Dict[str, Any], int]:
    """
    Recebe o cabeçalho de 8 bytes, aloca o buffer e lê o payload completo.
    Retorna (payload_dict, total_bytes_recebidos).
    """
    header = recv_exact(sock, 8)
    (msg_len,) = struct.unpack(">Q", header)
    raw_payload = recv_exact(sock, msg_len)
    return deserialize_payload(raw_payload), (8 + msg_len)


# =========================================================================================
# 2. PREPARAÇÃO E CACHE DOS SHARDS DOS CLIENTES (ISOLAMENTO DE DADOS)
# =========================================================================================

def prepare_distributed_shards(
    mod,
    dir_2017: str,
    dir_2018: str,
    shard_dir: str,
    num_clients: int = 6,
    alpha: float = 0.1,
    max_rows_per_file: int = 25000,
    synthetic_demo: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Prepara e salva em disco os arquivos `.pt` isolados de cada cliente (`client_0.pt` ...
    `client_{K-1}.pt`) e o conjunto de avaliação do servidor (`server_eval.pt`),
    garantindo que cada processo Cliente só enxergue o seu próprio silo local!
    """
    os.makedirs(shard_dir, exist_ok=True)
    meta_path = os.path.join(shard_dir, "cluster_metadata.json")

    X, y, years, silos, _ = mod.load_combined_2017_2018_dataset(
        dir_2017=dir_2017,
        dir_2018=dir_2018,
        max_rows_per_file=max_rows_per_file,
        synthetic_demo=synthetic_demo,
        seed=seed,
    )

    strat_key = [f"{y_i}_{yr_i}" for y_i, yr_i in zip(y, years)]
    idx_all = np.arange(len(X))
    idx_train, idx_test = train_test_split(idx_all, test_size=0.25, stratify=strat_key, random_state=seed)

    scaler = RobustScaler()
    X_train = np.clip(scaler.fit_transform(X[idx_train]), -15.0, 15.0).astype(np.float32)
    X_test = np.clip(scaler.transform(X[idx_test]), -15.0, 15.0).astype(np.float32)
    y_train, y_test = y[idx_train], y[idx_test]
    years_test = years[idx_test]

    partitions = mod.partition_dirichlet_non_iid(
        y_train, num_clients=num_clients, alpha=alpha, min_size=50, seed=seed
    )

    for cid, idxs in partitions.items():
        client_file = os.path.join(shard_dir, f"client_{cid}.pt")
        torch.save({
            "client_id": cid,
            "X": torch.tensor(X_train[idxs], dtype=torch.float32),
            "y": torch.tensor(y_train[idxs], dtype=torch.long),
        }, client_file)

    # O servidor guarda uma pequena amostra de protótipos de referência e o conjunto de teste
    rng = np.random.default_rng(seed)
    proto_idx = rng.choice(len(X_train), size=min(5000, len(X_train)), replace=False)
    server_file = os.path.join(shard_dir, "server_eval.pt")
    torch.save({
        "X_proto": torch.tensor(X_train[proto_idx], dtype=torch.float32),
        "y_proto": torch.tensor(y_train[proto_idx], dtype=torch.long),
        "X_test": torch.tensor(X_test, dtype=torch.float32),
        "y_test": torch.tensor(y_test, dtype=torch.long),
        "years_test": torch.tensor(years_test, dtype=torch.long),
    }, server_file)

    meta = {
        "input_dim": int(X_train.shape[1]),
        "num_classes": len(mod.CANONICAL_CLASSES),
        "num_clients": num_clients,
        "alpha": alpha,
        "total_train_samples": int(len(X_train)),
        "total_test_samples": int(len(X_test)),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


# =========================================================================================
# 3. PROCESSO SERVIDOR CENTRAL DE AGREGAÇÃO (TCP/IP + MOTOR LATENTE MAHALANOBIS)
# =========================================================================================

def run_server_node(args: argparse.Namespace) -> None:
    mod = load_v2_module()
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"

    meta_path = os.path.join(args.shard_dir, "cluster_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    server_data = torch.load(os.path.join(args.shard_dir, "server_eval.pt"), map_location="cpu", weights_only=False)
    X_proto = server_data["X_proto"].numpy()
    y_proto = server_data["y_proto"].numpy()
    X_test = server_data["X_test"].numpy()
    y_test = server_data["y_test"].numpy()
    years_test = server_data["years_test"].numpy()

    global_model = mod.TabularPatternRecognitionNet(
        input_dim=meta["input_dim"],
        embedding_dim=args.embedding_dim,
        num_classes=meta["num_classes"],
    ).to(device)

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((args.host, args.port))
    server_sock.listen(args.num_clients * 2)

    print("=========================================================================")
    print(f" [SERVIDOR FEDERADO TCP/IP] Escutando em {args.host}:{args.port} | Device: {device}")
    print(f" Aguardando {args.num_clients} clientes por rodada durante {args.rounds} rodadas...")
    print("=========================================================================")

    telemetry_logs = []
    cumulative_mb = 0.0

    for r in range(1, args.rounds + 1):
        round_start = time.time()
        global_state_cpu = {k: v.detach().cpu() for k, v in global_model.state_dict().items()}

        client_updates = []
        round_bytes_tx = 0
        round_bytes_rx = 0

        # Aguarda a conexão dos K clientes para a rodada r
        for _ in range(args.num_clients):
            conn, addr = server_sock.accept()
            with conn:
                # 1. Recebe o pedido de registro do cliente
                hello_msg, b_rx1 = recv_framed_msg(conn)
                round_bytes_rx += b_rx1
                cid = hello_msg["client_id"]

                # 2. Envia os pesos globais da rodada r + hiperparâmetros de controle
                b_tx = send_framed_msg(conn, {
                    "type": "GLOBAL_MODEL",
                    "round": r,
                    "mu_prox": args.mu_prox,
                    "local_epochs": args.local_epochs,
                    "lr": args.lr,
                    "state_dict": global_state_cpu,
                })
                round_bytes_tx += b_tx

                # 3. Recebe os pesos atualizados após o treinamento local do cliente
                update_msg, b_rx2 = recv_framed_msg(conn)
                round_bytes_rx += b_rx2

                client_updates.append({
                    "client_id": cid,
                    "num_samples": update_msg["num_samples"],
                    "train_loss": update_msg["train_loss"],
                    "client_time_sec": update_msg["train_time_sec"],
                    "state_dict": update_msg["state_dict"],
                })

        # Agregação Federada Ponderada no Servidor
        total_round_samples = sum(u["num_samples"] for u in client_updates)
        new_global_state = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_state_cpu.items()}

        for u in client_updates:
            w_factor = u["num_samples"] / float(total_round_samples)
            for k, v in u["state_dict"].items():
                new_global_state[k] += v.to(torch.float32) * w_factor

        global_model.load_state_dict({k: v.to(device) for k, v in new_global_state.items()})
        round_duration = time.time() - round_start

        # Avaliação no Servidor: Softmax vs. Motor Híbrido k-NN no Espaço Latente
        _, _, Z_proto = mod.extract_embeddings_and_logits(global_model, X_proto, device=device)
        _, probs_test, Z_test = mod.extract_embeddings_and_logits(global_model, X_test, device=device)

        pred_soft = np.argmax(probs_test, axis=1)
        soft_f1 = float(f1_score(y_test, pred_soft, average="macro"))

        scaler_z = StandardScaler()
        Z_p_s = scaler_z.fit_transform(Z_proto)
        Z_t_s = scaler_z.transform(Z_test)

        knn_euc = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_p_s, y_proto)
        euc_f1 = float(f1_score(y_test, knn_euc.predict(Z_t_s), average="macro"))

        lw = LedoitWolf().fit(Z_p_s)
        eigvals, eigvecs = np.linalg.eigh(lw.precision_)
        W_lw = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 1e-8, None))) @ eigvecs.T
        knn_maha = KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance", n_jobs=-1).fit(Z_p_s @ W_lw, y_proto)
        maha_f1 = float(f1_score(y_test, knn_maha.predict(Z_t_s @ W_lw), average="macro"))

        geom = mod.compute_latent_geometry_metrics(Z_test, y_test, years_test)

        mb_tx = round_bytes_tx / (1024.0 * 1024.0)
        mb_rx = round_bytes_rx / (1024.0 * 1024.0)
        round_mb = mb_tx + mb_rx
        cumulative_mb += round_mb

        row = {
            "Round": r,
            "Clients_Connected": len(client_updates),
            "MB_Downlink_TX": round(mb_tx, 4),
            "MB_Uplink_RX": round(mb_rx, 4),
            "Cumulative_Traffic_MB": round(cumulative_mb, 4),
            "Round_Latency_Sec": round(round_duration, 3),
            "Softmax_MacroF1": round(soft_f1, 4),
            "kNN_Euclidean_MacroF1": round(euc_f1, 4),
            "kNN_Mahalanobis_MacroF1": round(maha_f1, 4),
            "FDR": round(geom["FDR"], 4),
        }
        telemetry_logs.append(row)

        print(
            f" [Rodada {r:02d}/{args.rounds:02d}] Tráfego: {round_mb:.2f} MB (Acum: {cumulative_mb:.2f} MB) | "
            f"Tempo: {round_duration:.2f}s | Softmax F1: {soft_f1:.4f} -> k-NN Maha F1: {maha_f1:.4f}"
        )

    server_sock.close()

    os.makedirs(args.output_dir, exist_ok=True)
    df_tel = pd.DataFrame(telemetry_logs)
    csv_path = os.path.join(args.output_dir, "network_telemetry_log.csv")
    df_tel.to_csv(csv_path, index=False)

    with open(os.path.join(args.output_dir, "table_network_telemetry.tex"), "w", encoding="utf-8") as f:
        f.write(df_tel.to_latex(index=False, float_format="%.4f"))

    # Gera Figura 7: Telemetria de Rede (Custo de Comunicação em MB vs. Macro-F1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)
    ax1.plot(df_tel["Cumulative_Traffic_MB"], df_tel["Softmax_MacroF1"], "--o", color="#c44e52", linewidth=2, label="Cabeçalho Softmax Global")
    ax1.plot(df_tel["Cumulative_Traffic_MB"], df_tel["kNN_Euclidean_MacroF1"], "-^", color="#55a868", linewidth=2, label="Embeddings + k-NN Euclidiano")
    ax1.plot(df_tel["Cumulative_Traffic_MB"], df_tel["kNN_Mahalanobis_MacroF1"], "-s", color="#4c72b0", linewidth=2, label="Embeddings + k-NN Mahalanobis-LW")
    ax1.set_xlabel("Tráfego de Rede Acumulado (Megabytes - TCP/IP)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Macro-F1 Score (Servidor)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Eficiência de Comunicação: Macro-F1 vs. Megabytes Transmitidos", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="lower right")

    ax2.bar(df_tel["Round"] - 0.18, df_tel["MB_Downlink_TX"], width=0.35, color="#4c72b0", label="Downlink (Servidor -> Clientes)")
    ax2.bar(df_tel["Round"] + 0.18, df_tel["MB_Uplink_RX"], width=0.35, color="#dd8452", label="Uplink (Clientes -> Servidor)")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(df_tel["Round"], df_tel["Round_Latency_Sec"], "-o", color="#2b2b2b", linewidth=1.8, label="Latência da Rodada (s)")
    ax2.set_xlabel("Rodada de Comunicação TCP/IP", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Volume de Dados por Rodada (MB)", fontsize=9.5, fontweight="bold")
    ax2_twin.set_ylabel("Latência Total da Rodada (Segundos)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Telemetria de Banda (MB) e Latência por Rodada", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(fontsize=8, loc="upper left")
    ax2_twin.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "fig7_network_bandwidth_and_latency.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[SERVIDOR FINALIZADO] Log de telemetria TCP/IP e Figura 7 salvos em: {args.output_dir}")


# =========================================================================================
# 4. PROCESSO CLIENTE INDEPENDENTE (ISOLADO EM PROCESSO DE SISTEMA OPERACIONAL)
# =========================================================================================

def run_client_node(args: argparse.Namespace) -> None:
    """
    Executa um nó Cliente Federado independente que carrega apenas seu arquivo local
    `client_{id}.pt`, conecta via TCP/IP ao Servidor, recebe o modelo global, treina
    localmente e devolve os tensores atualizados pela rede.
    """
    mod = load_v2_module()
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"

    meta_path = os.path.join(args.shard_dir, "cluster_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    shard_file = os.path.join(args.shard_dir, f"client_{args.client_id}.pt")
    shard = torch.load(shard_file, map_location="cpu", weights_only=False)
    X_local: torch.Tensor = shard["X"]
    y_local: torch.Tensor = shard["y"]

    local_model = mod.TabularPatternRecognitionNet(
        input_dim=meta["input_dim"],
        embedding_dim=args.embedding_dim,
        num_classes=meta["num_classes"],
    ).to(device)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(X_local, y_local)
    eff_bs = min(128, max(8, len(X_local) // 2))
    loader = DataLoader(dataset, batch_size=eff_bs, shuffle=True, drop_last=len(X_local) > eff_bs)

    # Conecta ao servidor na rodada solicitada (ou em todas as rodadas se multi_round=True)
    rounds_to_run = range(1, args.rounds + 1) if args.client_loop_rounds else [1]

    for _ in rounds_to_run:
        # Tenta conectar com retry automático caso o servidor esteja processando outro cliente
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connected = False
        for _ in range(60):
            try:
                sock.connect((args.host, args.port))
                connected = True
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(0.25)

        if not connected:
            raise RuntimeError(f"Cliente {args.client_id} não conseguiu conectar em {args.host}:{args.port}")

        with sock:
            # 1. Envia Handshake de Registro
            send_framed_msg(sock, {
                "type": "REGISTER_CLIENT",
                "client_id": args.client_id,
                "num_samples": len(X_local),
            })

            # 2. Recebe Pesos Globais do Servidor
            srv_msg, _ = recv_framed_msg(sock)
            global_state = srv_msg["state_dict"]
            mu_prox = float(srv_msg["mu_prox"])
            local_epochs = int(srv_msg["local_epochs"])
            lr = float(srv_msg["lr"])

            local_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
            global_params = [p.detach().clone() for p in local_model.parameters()]

            # 3. Treinamento Local no Silo Privado do Cliente
            t0 = time.time()
            local_model.train()
            optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)

            total_loss = 0.0
            steps = 0
            for _ in range(local_epochs):
                for bx, by in loader:
                    if len(bx) < 2:
                        continue
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    logits, _ = local_model(bx)
                    ce_loss = criterion(logits, by)

                    if mu_prox > 0.0:
                        prox_term = 0.0
                        for lp, gp in zip(local_model.parameters(), global_params):
                            prox_term += torch.sum((lp - gp) ** 2)
                        loss = ce_loss + (mu_prox / 2.0) * prox_term
                    else:
                        loss = ce_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=5.0)
                    optimizer.step()
                    total_loss += float(loss.item())
                    steps += 1

            train_time = time.time() - t0
            updated_cpu = {k: v.detach().cpu() for k, v in local_model.state_dict().items()}

            # 4. Devolve Pesos Atualizados via Socket TCP/IP ao Servidor
            send_framed_msg(sock, {
                "type": "LOCAL_UPDATE",
                "client_id": args.client_id,
                "num_samples": len(X_local),
                "train_loss": total_loss / max(1, steps),
                "train_time_sec": train_time,
                "state_dict": updated_cpu,
            })


# =========================================================================================
# 5. ORQUESTRADOR AUTOMÁTICO DE CLUSTER REAL (SERVIDOR + K PROCESSOS CLIENTES)
# =========================================================================================

def run_cluster_orchestrator(args: argparse.Namespace) -> None:
    """
    Prepara os shards isolados em disco, inicia o Servidor TCP em um processo próprio
    e dispara os K Clientes em processos independentes do Sistema Operacional a cada rodada.
    """
    mod = load_v2_module()
    print("=========================================================================")
    print(" [ORQUESTRADOR DE CLUSTER TCP/IP] Preparando Shards Isolados dos Clientes...")
    print("=========================================================================")

    prepare_distributed_shards(
        mod=mod,
        dir_2017=args.dir_2017,
        dir_2018=args.dir_2018,
        shard_dir=args.shard_dir,
        num_clients=args.num_clients,
        alpha=args.alpha,
        max_rows_per_file=args.max_rows_per_file,
        synthetic_demo=args.synthetic_demo,
        seed=args.seed,
    )

    script_path = os.path.abspath(__file__)
    server_cmd = [
        sys.executable, script_path,
        "--role", "server",
        "--host", args.host,
        "--port", str(args.port),
        "--shard_dir", args.shard_dir,
        "--output_dir", args.output_dir,
        "--num_clients", str(args.num_clients),
        "--rounds", str(args.rounds),
        "--local_epochs", str(args.local_epochs),
        "--embedding_dim", str(args.embedding_dim),
        "--lr", str(args.lr),
        "--mu_prox", str(args.mu_prox),
    ]
    if args.force_cpu:
        server_cmd.append("--force_cpu")

    # Inicia o processo do Servidor Central TCP/IP
    server_proc = subprocess.Popen(server_cmd)
    time.sleep(1.5)  # Aguarda o bind do socket TCP

    try:
        for r in range(1, args.rounds + 1):
            client_procs = []
            for cid in range(args.num_clients):
                client_cmd = [
                    sys.executable, script_path,
                    "--role", "client",
                    "--client_id", str(cid),
                    "--host", args.host,
                    "--port", str(args.port),
                    "--shard_dir", args.shard_dir,
                    "--embedding_dim", str(args.embedding_dim),
                ]
                if args.force_cpu:
                    client_cmd.append("--force_cpu")
                p = subprocess.Popen(client_cmd)
                client_procs.append(p)

            # Aguarda todos os processos clientes da rodada concluírem o envio TCP
            for p in client_procs:
                p.wait()

        server_proc.wait()
    finally:
        if server_proc.poll() is None:
            server_proc.terminate()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parte 2: Cluster Cliente-Servidor Real via Sockets TCP/IP")
    parser.add_argument("--role", type=str, choices=["cluster", "prepare", "server", "client"], default="cluster",
                        help="'cluster' dispara servidor + clientes automaticamente; 'server' e 'client' permitem rodar em terminais separados.")
    parser.add_argument("--client_id", type=int, default=0, help="ID do cliente quando --role client")
    parser.add_argument("--client_loop_rounds", action="store_true", help="Se ativo no modo client manual, executa todas as rodadas em loop.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Endereço IP do Servidor Federado")
    parser.add_argument("--port", type=int, default=9095, help="Porta TCP do Servidor Federado")
    parser.add_argument("--dir_2017", type=str, default="./data/CIC-IDS2017")
    parser.add_argument("--dir_2018", type=str, default="./data/CSE-CIC-IDS2018")
    parser.add_argument("--shard_dir", type=str, default="./federated_shards")
    parser.add_argument("--output_dir", type=str, default="./results_2017_2018")
    parser.add_argument("--num_clients", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--mu_prox", type=float, default=0.05)
    parser.add_argument("--max_rows_per_file", type=int, default=30000)
    parser.add_argument("--synthetic_demo", action="store_true")
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.role == "prepare":
        mod = load_v2_module()
        prepare_distributed_shards(
            mod, args.dir_2017, args.dir_2018, args.shard_dir,
            num_clients=args.num_clients, alpha=args.alpha,
            max_rows_per_file=args.max_rows_per_file,
            synthetic_demo=args.synthetic_demo, seed=args.seed
        )
        print(f"[SHARDS PRONTOS] Dados particionados e isolados em: {args.shard_dir}")
    elif args.role == "server":
        run_server_node(args)
    elif args.role == "client":
        run_client_node(args)
    else:
        run_cluster_orchestrator(args)