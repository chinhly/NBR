import argparse
import csv
import gc
import itertools
import json
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import cornac
import numpy as np
import optuna
import torch
from scipy.sparse import csr_matrix, vstack
from cornac.data import Reader
from cornac.metrics import NDCG, HitRatio, Recall
from cornac.eval_methods.next_basket_evaluation import (
    NextBasketEvaluation,
    ranking_eval as next_basket_ranking_eval,
)
from cornac.hyperopt import Continuous, Discrete, OptunaSearch
from cornac.models import GPTop, TIFUKNN, UPCF, DNNTSP, Beacon, NextBasketRecommender


class SafeUPCF(UPCF):
    """UPCF wrapper compatible with both similaripy <= 0.2.0 and newer versions."""

    def score(self, user_idx, history_baskets, **kwargs):
        import similaripy as sim

        items = list(set(itertools.chain.from_iterable(history_baskets)))
        current_user_item_matrix = csr_matrix(
            (np.ones(len(items)), (np.zeros(len(items)), items)),
            shape=(1, self.total_items),
            dtype="float32",
        )
        current_user_wise_popularity = self._get_user_wise_popularity(history_baskets)
        user_wise_popularity = vstack(
            [current_user_wise_popularity, self.user_wise_popularity]
        )
        user_item_matrix = vstack([current_user_item_matrix, self.user_item_matrix])
        user_sim = sim.asymmetric_cosine(
            user_item_matrix, alpha=self.asymmetry, target_rows=[0], verbose=False
        )
        scores = (
            sim.dot_product(
                user_sim.power(self.locality).tocsr()[[0]],
                user_wise_popularity,
                verbose=False,
            )
            .toarray()
            .squeeze()
        )
        return scores


class SafeBeacon(Beacon):
    """Beacon wrapper fixing SciPy sum(1).toarray() bug and isolating TF1 graphs across Optuna trials."""

    def _normalize(self, adj_matrix):
        """Symmetrically normalize adjacency matrix across SciPy/NumPy versions."""
        from scipy.sparse import diags

        row_sum = np.asarray(adj_matrix.sum(1), dtype="float32").ravel()
        d_inv_sqrt = np.power(
            row_sum,
            -0.5,
            out=np.zeros_like(row_sum, dtype="float32"),
            where=row_sum != 0,
        )
        d_mat_inv_sqrt = diags(d_inv_sqrt)
        normalized_matrix = (
            adj_matrix.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
        )
        return normalized_matrix.tocsr()

    def fit(self, train_set, val_set=None):
        import tensorflow.compat.v1 as tf

        self._tf_graph = tf.Graph()
        with self._tf_graph.as_default():
            return super().fit(train_set, val_set)


def _release_model(model):
    inner = getattr(model, "model", None)
    session = getattr(inner, "session", None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass


class NextBasketOptunaSearch(OptunaSearch):
    """Cornac OptunaSearch adapted for NextBasketRecommender evaluation and memory cleanup."""

    def _cleanup_non_best_trials(self):
        trial_models = getattr(self, "_trial_models", None)
        if not trial_models:
            return
        kept = []
        for m in trial_models:
            if m is self.best_model:
                kept.append(m)
            else:
                _release_model(m)
        self._trial_models = kept
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _fit_trial(self, trial, params, train_set, val_set):
        self._cleanup_non_best_trials()
        fitted = super()._fit_trial(trial, params, train_set, val_set)
        self._trial_models.append(fitted)
        return fitted

    def _evaluate(self, model, train_set, val_set):
        if isinstance(model, NextBasketRecommender):
            model.transform(val_set)
            avg_results, _ = next_basket_ranking_eval(
                model=model,
                metrics=[self.metric],
                train_set=train_set,
                test_set=val_set,
                repetition_eval=self.eval_method.repetition_eval,
                exploration_eval=self.eval_method.exploration_eval,
                exclude_unknowns=self.eval_method.exclude_unknowns,
                verbose=False,
            )
            return float(avg_results["conventional"][0])
        return super()._evaluate(model, train_set, val_set)

    def fit(self, train_set, val_set=None):
        self._trial_models = []
        try:
            return super().fit(train_set, val_set)
        finally:
            self._cleanup_non_best_trials()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Tune Cornac NBR models using Cornac OptunaSearch on validation set only."
    )
    parser.add_argument("--data_name", type=str, default="tafeng")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gptop", "tifuknn", "upcf", "dnntsp", "beacon"],
        choices=["gptop", "tifuknn", "upcf", "dnntsp", "beacon"],
    )
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument(
        "--metric",
        type=str,
        default="ndcg",
        choices=["ndcg", "recall", "hitratio"],
    )
    parser.add_argument("--metric_k", type=int, default=10)
    parser.add_argument("--dnntsp_epochs", type=int, default=40)
    parser.add_argument("--beacon_epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_dir", type=str, default="optuna_results")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def load_data(args):
    reader = Reader(
        min_basket_size=3,
        max_basket_size=50,
        min_basket_sequence=2,
    )
    if args.data_path is not None:
        return reader.read(args.data_path, fmt="UBITJson", sep="\t")

    local_file = f"{args.data_name}_basket.txt"
    if os.path.exists(local_file):
        return reader.read(local_file, fmt="UBITJson", sep="\t")

    if args.data_name == "tafeng":
        return cornac.datasets.tafeng.load_basket(reader=reader)

    raise FileNotFoundError(
        f"Dataset file '{local_file}' not found. Provide --data_path /path/to/basket.txt."
    )


def build_opt_metric(name, k):
    name = name.lower()
    if name == "ndcg":
        return NDCG(k=k)
    if name == "recall":
        return Recall(k=k)
    if name == "hitratio":
        return HitRatio(k=k)
    raise ValueError(f"Unsupported metric: {name}")


def _ensure_dgl_available():
    """Use installed DGL if working; otherwise install a pure-PyTorch shim for DNNTSP."""
    import sys
    import types

    try:
        import dgl  # noqa: F401
        import dgl.function  # noqa: F401
        return
    except Exception:
        for mod_name in [k for k in sys.modules if k == "dgl" or k.startswith("dgl.")]:
            sys.modules.pop(mod_name, None)

    class _PureTorchDGLGraph:
        def __init__(self, src, dst, num_nodes, device="cpu"):
            self._src = src
            self._dst = dst
            self._num_nodes = int(num_nodes)
            self.device = device
            self.ndata = {}
            self.edata = {}

        def to(self, device):
            self.device = device
            return self

        def local_var(self):
            return _PureTorchDGLGraph(
                self._src, self._dst, self._num_nodes, device=self.device
            )

        def batch_num_nodes(self):
            return [self._num_nodes]

        def update_all(self, message_func, reduce_func):
            op, u_key, e_key, msg_key = message_func
            red_op, red_in, out_key = reduce_func
            if op != "u_mul_e" or red_op != "sum" or msg_key != red_in:
                raise NotImplementedError(
                    f"Unsupported DGL shim ops: {message_func}, {reduce_func}"
                )

            n = self.ndata[u_key]
            e = self.edata[e_key]  # (E, T, 1)
            num_nodes = self._num_nodes
            t_steps = e.shape[1]

            if num_nodes == 0:
                self.ndata[out_key] = n.new_zeros((0, t_steps, n.shape[-1]))
                return

            if e.shape[0] == num_nodes * num_nodes:
                w = e.squeeze(-1).view(num_nodes, num_nodes, t_steps)
                if n.dim() == 2:
                    self.ndata[out_key] = torch.einsum("uvt,uf->vtf", w, n)
                else:
                    self.ndata[out_key] = torch.einsum("uvt,utf->vtf", w, n)
            else:
                src_idx = torch.as_tensor(self._src, dtype=torch.long, device=n.device)
                dst_idx = torch.as_tensor(self._dst, dtype=torch.long, device=n.device)
                n_src = n[src_idx] if n.dim() == 3 else n[src_idx].unsqueeze(1)
                msg = n_src * e
                out = n.new_zeros((num_nodes, t_steps, n.shape[-1]))
                out.index_add_(0, dst_idx, msg)
                self.ndata[out_key] = out

    def _dgl_graph(data, num_nodes=None):
        src, dst = data
        src_list = list(src)
        dst_list = list(dst)
        if num_nodes is None:
            num_nodes = max(max(src_list, default=-1), max(dst_list, default=-1)) + 1
        return _PureTorchDGLGraph(src_list, dst_list, num_nodes)

    dgl_mod = types.ModuleType("dgl")
    dgl_mod.DGLGraph = _PureTorchDGLGraph
    dgl_mod.graph = _dgl_graph

    fn_mod = types.ModuleType("dgl.function")
    fn_mod.u_mul_e = lambda u, e, out: ("u_mul_e", u, e, out)
    fn_mod.sum = lambda msg, out: ("sum", msg, out)
    dgl_mod.function = fn_mod

    sys.modules["dgl"] = dgl_mod
    sys.modules["dgl.function"] = fn_mod
    print("[Info] DGL not found; using pure-PyTorch graph ops for DNNTSP.")


def resolve_dnntsp_device(requested):
    _ensure_dgl_available()
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    try:
        import dgl

        dgl.graph(([0], [0])).to("cuda:0")
        return "cuda:0"
    except Exception as exc:
        print(
            f"[Warning] CUDA is available in PyTorch but DGL CUDA failed ({exc}); "
            "falling back to CPU for DNNTSP."
        )
        return "cpu"


def get_max_seq_length(eval_method):
    datasets = [eval_method.train_set, eval_method.val_set, eval_method.test_set]
    return max(
        max(len(bids) for bids in ds.user_basket_data.values())
        for ds in datasets
        if ds is not None and len(ds.user_basket_data) > 0
    )


def _build_tpe_sampler(storage, study_name, base_seed):
    """Avoid replaying initial TPESampler RNG sequences when resuming a stored study."""
    sampler_seed = base_seed
    if storage is not None and base_seed is not None:
        try:
            existing_study = optuna.load_study(study_name=study_name, storage=storage)
            sampler_seed = base_seed + len(existing_study.trials)
        except KeyError:
            pass
    return optuna.samplers.TPESampler(seed=sampler_seed)


def build_search_entries(args, next_basket_eval, opt_metric, storage):
    selected = set(args.models)
    entries = []

    if "gptop" in selected:
        gptop_grid = {
            "use_global_popularity": [True, False],
            "use_personalized_popularity": [True, False],
            "use_quantity": [True, False],
        }
        search = NextBasketOptunaSearch(
            model=GPTop(name="GPTop"),
            space=[
                Discrete("use_global_popularity", gptop_grid["use_global_popularity"]),
                Discrete(
                    "use_personalized_popularity",
                    gptop_grid["use_personalized_popularity"],
                ),
                Discrete("use_quantity", gptop_grid["use_quantity"]),
            ],
            metric=opt_metric,
            eval_method=next_basket_eval,
            n_trials=min(args.n_trials, 8),
            sampler=optuna.samplers.GridSampler(gptop_grid, seed=args.seed),
            storage=storage,
            study_name=f"gptop_{args.data_name}_{opt_metric.name}_seed{args.seed}",
        )
        search.verbose = args.debug
        entries.append(("gptop", "GPTop", search, {}))

    if "tifuknn" in selected:
        study_name = f"tifuknn_{args.data_name}_{opt_metric.name}_seed{args.seed}"
        search = NextBasketOptunaSearch(
            model=TIFUKNN(name="TIFUKNN", verbose=args.debug),
            space=[
                Discrete("n_neighbors", [50, 100, 200, 300, 500, 900]),
                Continuous("within_decay_rate", low=0.1, high=1.0),
                Continuous("group_decay_rate", low=0.1, high=1.0),
                Continuous("alpha", low=0.0, high=1.0),
                Discrete("n_groups", [3, 5, 7, 10, 15, 20]),
            ],
            metric=opt_metric,
            eval_method=next_basket_eval,
            n_trials=args.n_trials,
            sampler=_build_tpe_sampler(storage, study_name, args.seed),
            storage=storage,
            study_name=study_name,
        )
        search.verbose = args.debug
        entries.append(("tifuknn", "TIFUKNN", search, {}))

    if "upcf" in selected:
        study_name = f"upcf_{args.data_name}_{opt_metric.name}_seed{args.seed}"
        search = NextBasketOptunaSearch(
            model=SafeUPCF(name="UPCF", verbose=args.debug),
            space=[
                Discrete("recency", [0, 1, 5, 10, 25]),
                Discrete("locality", [1, 5, 10, 50, 100]),
                Continuous("asymmetry", low=0.0, high=1.0),
            ],
            metric=opt_metric,
            eval_method=next_basket_eval,
            n_trials=args.n_trials,
            sampler=_build_tpe_sampler(storage, study_name, args.seed),
            storage=storage,
            study_name=study_name,
        )
        search.verbose = args.debug
        entries.append(("upcf", "UPCF", search, {}))

    if "dnntsp" in selected:
        dnntsp_device = resolve_dnntsp_device(args.device)
        study_name = f"dnntsp_{args.data_name}_{opt_metric.name}_seed{args.seed}"
        search = NextBasketOptunaSearch(
            model=DNNTSP(
                name="DNNTSP",
                optimizer="adam",
                n_epochs=args.dnntsp_epochs,
                device=dnntsp_device,
                trainable=True,
                verbose=args.debug,
                seed=args.seed,
            ),
            space=[
                Discrete("emb_dim", [16, 32, 64, 128]),
                Discrete(
                    "loss_type",
                    ["bpr", "mse", "weight_mse", "multi_label_soft_margin"],
                ),
                Continuous("lr", low=1e-4, high=1e-2, log=True),
                Discrete("weight_decay", [0.0, 1e-5, 1e-4, 1e-3]),
                Discrete("batch_size", [32, 64, 128]),
            ],
            metric=opt_metric,
            eval_method=next_basket_eval,
            n_trials=args.n_trials,
            sampler=_build_tpe_sampler(storage, study_name, args.seed),
            storage=storage,
            study_name=study_name,
        )
        search.verbose = args.debug
        entries.append(
            (
                "dnntsp",
                "DNNTSP",
                search,
                {"optimizer": "adam", "n_epochs": args.dnntsp_epochs},
            )
        )

    if "beacon" in selected:
        max_seq_length = get_max_seq_length(next_basket_eval)
        study_name = f"beacon_{args.data_name}_{opt_metric.name}_seed{args.seed}"
        search = NextBasketOptunaSearch(
            model=SafeBeacon(
                name="Beacon",
                max_seq_length=max_seq_length,
                n_epochs=args.beacon_epochs,
                trainable=True,
                verbose=args.debug,
                seed=args.seed,
            ),
            space=[
                Discrete("emb_dim", [8, 16, 32, 64]),
                Discrete("rnn_unit", [8, 16, 32, 64]),
                Continuous("alpha", low=0.0, high=1.0),
                Discrete("rnn_cell_type", ["LSTM", "GRU"]),
                Continuous("dropout_rate", low=0.1, high=0.6),
                Discrete("nb_hop", [1, 2]),
                Continuous("lr", low=1e-4, high=1e-2, log=True),
                Discrete("batch_size", [32, 64]),
            ],
            metric=opt_metric,
            eval_method=next_basket_eval,
            n_trials=args.n_trials,
            sampler=_build_tpe_sampler(storage, study_name, args.seed),
            storage=storage,
            study_name=study_name,
        )
        search.verbose = args.debug
        entries.append(
            (
                "beacon",
                "Beacon",
                search,
                {"n_epochs": args.beacon_epochs},
            )
        )

    return entries


def save_trials_csv(study, csv_path):
    trials = study.trials
    param_keys = sorted({k for t in trials for k in t.params.keys()})
    fieldnames = ["trial_number", "state", "value"] + param_keys
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in trials:
            row = {
                "trial_number": t.number,
                "state": t.state.name,
                "value": t.value,
            }
            for k in param_keys:
                row[k] = t.params.get(k)
            writer.writerow(row)


def merge_and_save_best_params(json_path, model_key, entry):
    parent = os.path.dirname(os.path.abspath(json_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    existing = {}
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing[model_key] = entry
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            existing,
            f,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        )


def main():
    args = parse_arguments()
    os.makedirs(args.save_dir, exist_ok=True)

    data = load_data(args)

    next_basket_eval = NextBasketEvaluation(
        data=data,
        fmt="UBITJson",
        test_size=0.2,
        val_size=0.16,
        seed=args.seed,
        verbose=args.debug,
        exclude_unknowns=True,
    )

    opt_metric = build_opt_metric(args.metric, args.metric_k)

    if args.storage == "memory":
        storage = None
    elif args.storage is not None:
        storage = args.storage
    else:
        db_path = os.path.abspath(
            os.path.join(args.save_dir, f"optuna_{args.data_name}.db")
        )
        storage = f"sqlite:///{db_path}"

    best_params_path = args.output_json or os.path.join(
        args.save_dir, f"best_params_{args.data_name}.json"
    )
    entries = build_search_entries(args, next_basket_eval, opt_metric, storage)

    print(
        f"Tuning {len(entries)} model(s) on '{args.data_name}' "
        f"optimizing {opt_metric.name} (val_set only)..."
    )

    for model_key, model_name, search_model, fixed_params in entries:
        print(f"\n>>> Tuning {model_name} (n_trials={search_model.n_trials}) ...")
        search_model.fit(next_basket_eval.train_set, next_basket_eval.val_set)

        n_completed = len(
            search_model.study.get_trials(
                deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]
            )
        )
        entry = {
            "model_name": model_name,
            "metric": opt_metric.name,
            "best_val_score": float(search_model.best_score),
            "n_completed_trials": n_completed,
            "search_seed": args.seed,
            "fixed_params": fixed_params,
            "best_params": search_model.best_params,
        }
        merge_and_save_best_params(best_params_path, model_key, entry)

        trials_csv = os.path.join(
            args.save_dir, f"trials_{model_key}_{args.data_name}.csv"
        )
        save_trials_csv(search_model.study, trials_csv)

        print(
            f"[{model_name}] Best {opt_metric.name} = {search_model.best_score:.4f} | "
            f"params = {search_model.best_params}"
        )

        # Free best model resources before moving to the next model
        _release_model(search_model.best_model)
        search_model.best_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nSaved merged best params to: {os.path.abspath(best_params_path)}")


if __name__ == "__main__":
    main()
