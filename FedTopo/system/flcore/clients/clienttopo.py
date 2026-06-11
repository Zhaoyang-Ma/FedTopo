import time
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict

from flcore.clients.clientbase import Client, load_item, save_item


class clientTopo(Client):
    """FedTopo client: relation topology construction + topology-guided local training.

    Per-round local procedure:
        1. Train the local model under the guidance of the broadcast global topology
           (Rg, Sg) (paper Eq.(9)-(13)).
        2. After training, build class prototypes from local features and the local
           relation matrix Rk (paper Eq.(2)-(3)).
        3. Upload (Rk, nk), where nk holds the per-class sample counts.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        torch.manual_seed(0)

        # Topology-aware auxiliary loss weight lambda (paper Eq.(13), default 1.0).
        self.lamda = getattr(args, "lamda", 1.0)

        # Logit modulation strength gamma (paper Eq.(12), default 1.0);
        # larger values make similar negatives compete harder.
        self.topo_scale = getattr(args, "topo_scale", 1.0)

        # Number of Top-q negative classes q (paper Eq.(11), default 3).
        # None or <= 0 means use all locally-present negatives (paper "All" ablation).
        self.topo_topk = getattr(args, "topo_topk", 3)

        # Warm-up rounds: the global topology is unreliable in the earliest rounds,
        # so guidance is disabled until then (paper default 3).
        self.topo_warmup_rounds = getattr(args, "topo_warmup_rounds", 3)

        # Whether to use the reliability matrix Sg in local guidance (paper Eq.(9)).
        # True (default, paper setting): A_y = Rg(y,:) ⊙ Sg(y,:);
        # False (legacy behavior): ignore Sg, i.e. A_y = Rg(y,:).
        self.use_reliability = getattr(args, "use_reliability", True)

    def train(self):
        trainloader = self.load_train_data()

        model = load_item(self.role, "model", self.save_folder_name)

        # Global relation Rg and reliability matrix Sg broadcast by the server.
        global_relation = load_item("Server", "global_relation", self.save_folder_name)
        global_confidence = load_item("Server", "global_confidence", self.save_folder_name)

        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)

        model.to(self.device)
        model.train()

        start_time = time.time()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        # Local per-class sample counts, used for the missing-aware mask
        # (1_k(c) in paper Eq.(10)).
        local_class_counts = self.get_local_class_counts(trainloader).to(self.device)
        local_class_mask = (local_class_counts > 0).float()

        if global_relation is not None:
            global_relation = global_relation.to(self.device)
        if global_confidence is not None:
            global_confidence = global_confidence.to(self.device)

        # Collect local features to build the local relation matrix after training.
        protos = defaultdict(list)

        for step in range(max_local_epochs):
            for batch_idx, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                rep = model.base(x)
                output = model.head(rep)

                # Main objective: standard cross-entropy loss(o_k, y).
                loss_ce = self.loss(output, y)
                loss = loss_ce

                # Topology-guided auxiliary term: enabled only after warm-up,
                # when the global topology is available and lambda > 0.
                use_topology = (
                    global_relation is not None
                    and global_confidence is not None
                    and self.train_time_cost["num_rounds"] >= self.topo_warmup_rounds
                    and self.lamda > 0
                )

                if use_topology:
                    loss_topo = topology_aware_ce(
                        logits=output,
                        targets=y,
                        global_relation=global_relation,
                        global_confidence=global_confidence,
                        local_class_mask=local_class_mask,
                        topo_scale=self.topo_scale,
                        topo_topk=self.topo_topk,
                        use_reliability=self.use_reliability,
                    )
                    # Total loss (paper Eq.(13)): L_k = loss(o_k, y) + lambda * loss(o'_k, y).
                    loss = loss_ce + self.lamda * loss_topo

                # Accumulate local features (detached, no gradient flow).
                for sample_idx, yy in enumerate(y):
                    protos[yy.item()].append(rep[sample_idx, :].detach())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Build local prototypes, local relation matrix Rk and class counts nk.
        local_protos = agg_func(protos)
        local_relation, class_counts = compute_local_relation(
            local_protos=local_protos,
            raw_protos=protos,
            num_classes=self.num_classes,
            device=self.device,
        )

        save_item(local_relation, self.role, "relation", self.save_folder_name)
        save_item(class_counts, self.role, "class_counts", self.save_folder_name)
        save_item(model, self.role, "model", self.save_folder_name)

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start_time

    def get_local_class_counts(self, trainloader):
        """Count the per-class samples in this client's training set (for the missing mask)."""
        class_counts = torch.zeros(self.num_classes)
        for x, y in trainloader:
            for yy in y:
                class_counts[int(yy.item())] += 1
        return class_counts

    def test_metrics(self):
        # At test time FedTopo uses only the local model's raw logits;
        # the global topology is not involved in inference (no inference overhead).
        testloader = self.load_test_data()
        model = load_item(self.role, "model", self.save_folder_name)

        model.to(self.device)
        model.eval()

        test_acc = 0
        test_num = 0
        with torch.no_grad():
            for x, y in testloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                output = model(x)
                test_acc += torch.sum(torch.argmax(output, dim=1) == y).item()
                test_num += y.shape[0]

        return test_acc, test_num, 0


def topology_aware_ce(logits, targets, global_relation, global_confidence,
                      local_class_mask, topo_scale=1.0, topo_topk=3,
                      use_reliability=True):
    """Topology-guided cross-entropy (the auxiliary term loss(o'_k, y) of paper Eq.(9)-(13)).

    Idea:
        For the ground-truth class y, read row y of the global relation Rg(y,:) and of
        the reliability matrix Sg(y,:). Select the Top-q locally-present negatives that
        are both similar to y and reliable, and raise their logits to create stronger
        competition, forcing the local model to push confusable classes further apart.

    Correspondence with the paper:
        A_y     = Rg(y,:) ⊙ Sg(y,:)                        (Eq.(9))
        Ã_y(c)  = A_y(c) · 1_k(c) · 1[c != y]              (Eq.(10))
        B_y     = Top_q(Ã_y)                               (Eq.(11))
        o'_k    = o_k + gamma * B_y                        (Eq.(12))

    Args:
        logits:            [B, C] local model output logits o_k.
        targets:           [B] ground-truth labels y.
        global_relation:   [C, C] global relation matrix Rg.
        global_confidence: [C, C] reliability matrix Sg.
        local_class_mask:  [C] whether each class is present locally (paper 1_k(c)).
        topo_scale:        modulation strength gamma.
        topo_topk:         number of Top-q negatives q; None or <= 0 uses all local negatives.
        use_reliability:   whether to weight by Sg (False is equivalent to Sg=1, legacy behavior).

    Returns:
        loss_topo: scalar, cross-entropy of the topology-modulated logits loss(o'_k, y).
    """
    device = logits.device
    B, C = logits.shape

    targets = targets.to(device)
    global_relation = global_relation.to(device)
    global_confidence = global_confidence.to(device)
    local_class_mask = local_class_mask.to(device).float()

    # Read the relation and reliability rows for each sample's ground-truth class.
    topo_row = global_relation[targets]   # Rg(y,:), [B, C]
    if use_reliability:
        conf_row = global_confidence[targets]  # Sg(y,:), [B, C]
    else:
        conf_row = torch.ones_like(topo_row)

    # A_y = Rg(y,:) ⊙ Sg(y,:) (paper Eq.(9)).
    guidance = topo_row * conf_row        # [B, C]

    # Remove the ground-truth class itself (1[c != y] in paper Eq.(10)).
    true_mask = torch.zeros_like(guidance)
    true_mask.scatter_(1, targets.view(-1, 1), 1.0)
    negative_mask = 1.0 - true_mask

    # Keep only locally-present negatives (1_k(c) in paper Eq.(10)).
    existing_mask = local_class_mask.view(1, C).expand(B, C)

    guidance = guidance * negative_mask * existing_mask

    # Top-q selection (paper Eq.(11)): enhance only the few most similar, most reliable negatives.
    if topo_topk is not None and topo_topk > 0 and topo_topk < C:
        topk_values, topk_indices = torch.topk(guidance, k=topo_topk, dim=1)
        topk_mask = torch.zeros_like(guidance)
        topk_mask.scatter_(1, topk_indices, 1.0)
        guidance = guidance * topk_mask

    # o'_k = o_k + gamma * B_y (paper Eq.(12)): build a harder training target rather than
    # correcting the prediction.
    adjusted_logits = logits + topo_scale * guidance

    loss_topo = F.cross_entropy(adjusted_logits, targets)
    return loss_topo


def agg_func(protos):
    """Average the collected features of each class into a local prototype (paper Eq.(2))."""
    for label, proto_list in protos.items():
        if len(proto_list) > 1:
            proto = torch.zeros_like(proto_list[0])
            for item in proto_list:
                proto += item
            protos[label] = proto / len(proto_list)
        else:
            protos[label] = proto_list[0]
    return protos


def compute_local_relation(local_protos, raw_protos, num_classes, device):
    """Compute the local relation matrix Rk from local class prototypes (paper Eq.(3)).

    Rk(c, c') = (1 + cos(p_c, p_c')) / 2 ∈ [0, 1], rescaling cosine similarity from
    [-1, 1] to [0, 1]. A missing class (n_c = 0) has a zero prototype, and the related
    class-pair entries are masked to 0; the server ignores such pairs during aggregation
    based on class_counts.
    """
    if len(local_protos) == 0:
        relation = torch.zeros(num_classes, num_classes, device=device)
        class_counts = torch.zeros(num_classes, device=device)
        return relation, class_counts

    d = next(iter(local_protos.values())).shape[0]

    P = torch.zeros(num_classes, d, device=device)
    class_counts = torch.zeros(num_classes, device=device)
    for label, proto in local_protos.items():
        P[label] = proto.to(device)
        class_counts[label] = len(raw_protos[label])

    # Cosine similarity in [-1, 1], then rescaled to [0, 1].
    P_norm = F.normalize(P, p=2, dim=1)
    cos_sim = P_norm @ P_norm.t()
    relation = (1.0 + cos_sim) / 2.0

    # Zero out class pairs involving a missing class.
    class_mask = (class_counts > 0).float()
    pair_mask = class_mask.unsqueeze(0) * class_mask.unsqueeze(1)
    relation = relation * pair_mask

    # Set the diagonal of locally-present classes to 1 (strongest self-relation).
    eye = torch.eye(num_classes, device=device)
    relation = relation * (1.0 - eye) + eye * class_mask.view(-1, 1)

    return relation, class_counts
