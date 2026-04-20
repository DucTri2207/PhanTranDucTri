import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as fn
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
AMDGT_ROOT = ROOT / "AMDGT"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(AMDGT_ROOT) not in sys.path:
    sys.path.insert(0, str(AMDGT_ROOT))

import data_preprocess as data_preprocess_module
import model.AMNTDDA as amnt_module
from cpu_experiment_utils import (
    ExperimentLogger,
    default_save_dir,
    prepare_runtime_dataset,
    resolve_device,
    set_global_seed,
    str2bool,
    update_final_comparison,
)
from data_preprocess import data_processing, dgl_heterograph, dgl_similarity_graph, get_data, k_fold
from metric import get_metric
from model.AMNTDDA import AMNTDDA


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k_fold", type=int, default=10, help="k-fold cross validation")
    parser.add_argument("--epochs", type=int, default=1000, help="number of epochs to train")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="weight_decay")
    parser.add_argument("--random_seed", type=int, default=1234, help="random seed")
    parser.add_argument("--neighbor", type=int, default=20, help="neighbor")
    parser.add_argument("--negative_rate", type=float, default=1.0, help="negative_rate")
    parser.add_argument("--dataset", default="C-dataset", help="dataset")
    parser.add_argument("--dropout", default=0.2, type=float, help="dropout")
    parser.add_argument("--gt_layer", default=2, type=int, help="graph transformer layer")
    parser.add_argument("--gt_head", default=2, type=int, help="graph transformer head")
    parser.add_argument("--gt_out_dim", default=200, type=int, help="graph transformer output dimension")
    parser.add_argument("--hgt_layer", default=2, type=int, help="heterogeneous graph transformer layer")
    parser.add_argument("--hgt_head", default=8, type=int, help="heterogeneous graph transformer head")
    parser.add_argument("--hgt_in_dim", default=64, type=int, help="heterogeneous graph transformer input dimension")
    parser.add_argument("--hgt_head_dim", default=25, type=int, help="heterogeneous graph transformer head dimension")
    parser.add_argument("--hgt_out_dim", default=200, type=int, help="heterogeneous graph transformer output dimension")
    parser.add_argument("--tr_layer", default=2, type=int, help="transformer layer")
    parser.add_argument("--tr_head", default=4, type=int, help="transformer head")
    parser.add_argument("--device", default="cpu", help="device")
    parser.add_argument("--early_stop_patience", default=50, type=int, help="early stopping patience on AUC")
    parser.add_argument("--save_csv", default=True, type=str2bool, help="save csv results")
    parser.add_argument("--save_dir", default="", help="directory to store results")
    parser.add_argument("--cpu_threads", default=max(1, (os.cpu_count() or 4) // 2), type=int, help="cpu threads")
    parser.add_argument("--log_every", default=25, type=int, help="progress logging frequency")
    parser.add_argument("--max_folds", default=0, type=int, help="limit folds for smoke tests; 0 runs all")
    return parser


def clone_dataset_for_runtime(args):
    source_dataset_dir = AMDGT_ROOT / "data" / args.dataset
    runtime_dataset_dir = ROOT / "results_cpu" / "runtime_datasets" / "baseline_cpu" / args.dataset
    runtime_dataset_dir = prepare_runtime_dataset(source_dataset_dir, runtime_dataset_dir, args.k_fold)
    args.data_dir = str(runtime_dataset_dir).replace("\\", "/") + "/"
    return runtime_dataset_dir


def main():
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    args.device = str(device)
    args.exp_name = "baseline_cpu"
    args.save_dir = default_save_dir(ROOT, args.dataset, args.exp_name, args.save_dir)

    logger = ExperimentLogger(
        dataset=args.dataset,
        exp_name=args.exp_name,
        save_dir=args.save_dir,
        save_csv=args.save_csv,
        num_folds=args.k_fold if args.max_folds <= 0 else min(args.k_fold, args.max_folds),
    )
    logger.log_stage(f"boot device={device} save_dir={args.save_dir}")

    logger.log_stage("prepare_runtime_dataset")
    clone_dataset_for_runtime(args)
    logger.log_stage("set_preprocess_device")
    data_preprocess_module.device = device
    amnt_module.device = device

    logger.log_stage("set_global_seed")
    set_global_seed(args.random_seed)

    logger.log_stage("get_data")
    data = get_data(args)
    args.drug_number = data["drug_number"]
    args.disease_number = data["disease_number"]
    args.protein_number = data["protein_number"]
    logger.log_stage(
        f"data_ready drug={args.drug_number} disease={args.disease_number} protein={args.protein_number}"
    )

    logger.log_stage("data_processing")
    data = data_processing(data, args)
    logger.log_stage("k_fold")
    data = k_fold(data, args)
    logger.log_stage("build_similarity_graphs")
    drdr_graph, didi_graph, data = dgl_similarity_graph(data, args)

    drdr_graph = drdr_graph.to(device)
    didi_graph = didi_graph.to(device)

    drug_feature = torch.FloatTensor(data["drugfeature"]).to(device)
    disease_feature = torch.FloatTensor(data["diseasefeature"]).to(device)
    protein_feature = torch.FloatTensor(data["proteinfeature"]).to(device)

    run_folds = args.k_fold if args.max_folds <= 0 else min(args.k_fold, args.max_folds)
    logger.num_folds = run_folds
    logger.log_start(device, args)

    cross_entropy = nn.CrossEntropyLoss()

    for fold_idx in range(run_folds):
        logger.log_stage(f"fold={fold_idx} build_model")
        model = AMNTDDA(args).to(device)
        optimizer = optim.Adam(model.parameters(), weight_decay=args.weight_decay, lr=args.lr)

        best_metrics = {
            "AUC": 0.0,
            "AUPR": 0.0,
            "Accuracy": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "F1-score": 0.0,
            "Mcc": 0.0,
        }
        best_epoch = 0
        stale_epochs = 0

        X_train = torch.LongTensor(data["X_train"][fold_idx]).to(device)
        Y_train = torch.LongTensor(data["Y_train"][fold_idx]).to(device)
        X_test = torch.LongTensor(data["X_test"][fold_idx]).to(device)
        Y_test = data["Y_test"][fold_idx].flatten()

        logger.log_stage(f"fold={fold_idx} build_heterograph")
        drdipr_graph, data = dgl_heterograph(data, data["X_train"][fold_idx], args)
        drdipr_graph = drdipr_graph.to(device)

        for epoch in range(args.epochs):
            model.train()
            _, train_score = model(
                drdr_graph,
                didi_graph,
                drdipr_graph,
                drug_feature,
                disease_feature,
                protein_feature,
                X_train,
            )
            train_loss = cross_entropy(train_score, torch.flatten(Y_train))
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            with torch.no_grad():
                model.eval()
                _, test_score = model(
                    drdr_graph,
                    didi_graph,
                    drdipr_graph,
                    drug_feature,
                    disease_feature,
                    protein_feature,
                    X_test,
                )

            test_prob = fn.softmax(test_score, dim=-1)[:, 1].cpu().numpy()
            test_pred = torch.argmax(test_score, dim=-1).cpu().numpy()
            auc, aupr, accuracy, precision, recall, f1, mcc = get_metric(Y_test, test_pred, test_prob)

            if auc > best_metrics["AUC"]:
                best_epoch = epoch + 1
                stale_epochs = 0
                best_metrics = {
                    "AUC": auc,
                    "AUPR": aupr,
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1-score": f1,
                    "Mcc": mcc,
                }
            else:
                stale_epochs += 1

            if epoch == 0 or (epoch + 1) % args.log_every == 0 or stale_epochs == 0:
                logger.log_progress(fold_idx, epoch + 1, best_metrics["AUC"], stale_epochs)

            if stale_epochs >= args.early_stop_patience:
                break

        logger.add_fold(fold_idx, best_epoch, best_metrics)

    summary, _ = logger.finalize()
    comparison_path = update_final_comparison(ROOT, args.dataset, "baseline", summary)
    print(f"[{args.exp_name}] comparison_csv={comparison_path}")


if __name__ == "__main__":
    main()
