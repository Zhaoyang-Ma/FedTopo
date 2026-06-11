import time
import torch

from flcore.servers.serverbase import Server
from flcore.clients.clienttopo import clientTopo
from flcore.clients.clientbase import load_item, save_item


class FedTopo(Server):
    """FedTopo server: reliability-aware global topology aggregation.

    Per-round procedure:
        1. Select participating clients and broadcast the previous global topology (Rg, Sg).
        2. Clients train locally and upload their local relation matrix Rk and class
           counts nk.
        3. The server aggregates {Rk, nk} into a global relation matrix Rg and a
           reliability matrix Sg in a reliability-aware, missing-aware manner
           (paper Eq.(4)-(8)).

    Note: what is aggregated here is the relative inter-class relation, not prototype
    coordinates nor model parameters.
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientTopo)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        self.num_classes = args.num_classes

        # Numerical-stability term epsilon (the epsilon in paper Eq.(5)-(7)).
        self.reliability_eps = getattr(args, "reliability_eps", 1e-12)

        # Reliability-weight form:
        #   "harmonic" (paper Eq.(5), default): w = n_i * n_j / (n_i + n_j + eps),
        #       proportional to the harmonic mean of the two class counts;
        #   "min" (legacy implementation, for reproducing historical results): w = min(n_i, n_j).
        self.reliability_weight = getattr(args, "reliability_weight", "harmonic")

        # Minimum per-pair sample-count threshold. Not part of the paper; default 0 (off).
        # When positive, pairs whose min(n_i, n_j) is below it are excluded (legacy behavior).
        self.min_pair_count = getattr(args, "min_pair_count", 0)

        # Whether to EMA-smooth the global relation Rg (paper Eq.(8)) to suppress
        # round-to-round fluctuation.
        self.use_relation_ema = getattr(args, "use_relation_ema", True)
        # EMA coefficient rho (paper default 0.7).
        self.relation_ema_beta = getattr(args, "relation_ema_beta", 0.7)

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate heterogeneous models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.receive_relations()

            self.Budget.append(time.time() - s_t)
            print('-' * 50, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))

        if len(self.Budget[1:]) > 0:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()

    def receive_relations(self):
        """Collect the uploaded local relations and class counts, aggregate the global topology.

        Server-side outputs (saved to disk, broadcast in the next round):
            global_relation:   [C, C] global inter-class relation matrix Rg.
            global_confidence: [C, C] reliability matrix Sg, in [0, 1].
        """
        assert len(self.selected_clients) > 0

        self.uploaded_ids = []
        uploaded_relations = []
        uploaded_counts = []

        for client in self.selected_clients:
            self.uploaded_ids.append(client.id)

            relation = load_item(client.role, "relation", client.save_folder_name)
            counts = load_item(client.role, "class_counts", client.save_folder_name)

            if relation is None or counts is None:
                continue

            uploaded_relations.append(relation)
            uploaded_counts.append(counts)

        if len(uploaded_relations) == 0:
            print("[FedTopo] No valid relations uploaded in this round.")
            return

        new_global_relation, global_confidence, round_support = relation_aggregation(
            local_relations=uploaded_relations,
            local_counts=uploaded_counts,
            num_classes=self.num_classes,
            weight_type=self.reliability_weight,
            min_pair_count=self.min_pair_count,
            eps=self.reliability_eps,
        )

        # EMA smoothing (paper Eq.(8)): Rg_t = rho * Rg_{t-1} + (1 - rho) * R̃g_t.
        # For class pairs with no reliable observation this round, keep the previous
        # Rg_{t-1} so transiently unobserved relations are not erased.
        old_global_relation = load_item(self.role, "global_relation", self.save_folder_name)

        if self.use_relation_ema and old_global_relation is not None:
            old_global_relation = old_global_relation.to(new_global_relation.device)

            observed_mask = (round_support > 0).float()

            smoothed_relation = (
                self.relation_ema_beta * old_global_relation
                + (1.0 - self.relation_ema_beta) * new_global_relation
            )

            global_relation = observed_mask * smoothed_relation + (1.0 - observed_mask) * old_global_relation
        else:
            global_relation = new_global_relation

        # Set the diagonal to 1: strongest self-relation (the Rg_0 = I self-relation prior).
        eye = torch.eye(self.num_classes, device=global_relation.device)
        global_relation = global_relation * (1.0 - eye) + eye

        save_item(global_relation, self.role, "global_relation", self.save_folder_name)
        save_item(global_confidence, self.role, "global_confidence", self.save_folder_name)

        print("[FedTopo] Updated global_relation and global_confidence.")


def relation_aggregation(local_relations, local_counts, num_classes,
                         weight_type="harmonic", min_pair_count=0, eps=1e-12):
    """Reliability-aware, missing-aware global topology aggregation (paper Eq.(4)-(7)).

    Args:
        local_relations: list of [C, C], each client's local relation matrix Rk.
        local_counts:    list of [C], each client's per-class sample counts nk.
        num_classes:     number of classes C.
        weight_type:     reliability-weight form, "harmonic" (paper Eq.(5)) or "min" (legacy).
        min_pair_count:  minimum per-pair sample-count threshold, 0 disables it (paper setting).
        eps:             numerical-stability term epsilon.

    Aggregation logic:
        A pair (i, j) is aggregated only when the client holds both class i and class j
        (missing mask Mk, Eq.(4)). The pair weight wk follows the harmonic-mean form
        n_i * n_j / (n_i + n_j + eps) (paper Eq.(5)); better-represented pairs are more
        reliable and get larger weights.

    Returns:
        global_relation:   [C, C] global relation matrix Rg (Eq.(6)).
        global_confidence: [C, C] reliability matrix Sg, normalized to [0, 1] (Eq.(7)).
        round_support:     [C, C] this round's accumulated reliability weight sum Σ_k wk,
                           used to tell which pairs were effectively observed (for EMA retention).
    """
    assert len(local_relations) > 0

    device = local_relations[0].device

    sum_relation = torch.zeros(num_classes, num_classes, device=device)
    sum_weight = torch.zeros(num_classes, num_classes, device=device)

    for relation, counts in zip(local_relations, local_counts):
        relation = relation.to(device)
        counts = counts.to(device).float()

        n_i = counts.unsqueeze(1)  # [C, 1]
        n_j = counts.unsqueeze(0)  # [1, C]

        # Missing mask Mk(i, j) = 1[n_i > 0] · 1[n_j > 0] (paper Eq.(4)).
        mask = ((n_i > 0) & (n_j > 0)).float()

        # Reliability weight wk (paper Eq.(5)).
        if weight_type == "min":
            pair_weight = torch.minimum(n_i.expand_as(mask), n_j.expand_as(mask))
        else:
            pair_weight = (n_i * n_j) / (n_i + n_j + eps)

        pair_weight = pair_weight * mask

        # Optional minimum-count threshold (not in the paper; disabled by default).
        if min_pair_count and min_pair_count > 0:
            pair_count = torch.minimum(n_i.expand_as(mask), n_j.expand_as(mask))
            pair_weight = torch.where(
                pair_count >= float(min_pair_count),
                pair_weight,
                torch.zeros_like(pair_weight),
            )

        sum_relation += relation * pair_weight
        sum_weight += pair_weight

    # Global relation: reliability-weighted average (paper Eq.(6)).
    global_relation = sum_relation / (sum_weight + eps)
    # Pairs with no reliable observation from any client are set to 0.
    global_relation = torch.where(
        sum_weight > 0,
        global_relation,
        torch.zeros_like(global_relation),
    )

    # Reliability matrix Sg: this pair's support / the most strongly supported pair (paper Eq.(7)).
    max_weight = torch.max(sum_weight)
    if max_weight > 0:
        global_confidence = sum_weight / (max_weight + eps)
    else:
        global_confidence = torch.zeros_like(sum_weight)

    return global_relation, global_confidence, sum_weight
