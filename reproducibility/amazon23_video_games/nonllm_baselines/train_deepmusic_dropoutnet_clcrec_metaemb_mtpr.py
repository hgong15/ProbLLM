import argparse
import copy
import json
import os
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


RESULT_DIR = Path(__file__).resolve().parent
DEFAULT_EXTERNAL_ROOT = RESULT_DIR.parents[2]
USIM_ROOT = Path(os.environ.get("USIM_ROOT", DEFAULT_EXTERNAL_ROOT / "USIM-main"))
COLDREC_ROOT = Path(os.environ.get("COLDREC_ROOT", DEFAULT_EXTERNAL_ROOT / "ColdRec-github-fresh"))
sys.path.insert(0, str(RESULT_DIR))
sys.path.insert(0, str(COLDREC_ROOT))

from train_usim_gar_aldi import (  # noqa: E402
    build_user_pos,
    evaluate_all,
    evaluate_validation,
    evaluate_warmup,
    l2_reg_loss,
    mse_loss,
    resolve_device,
    sample_batches,
    set_seed,
)

from model.DropoutNet import DropoutNet_Learner  # noqa: E402
from model.Heater import Heater_Learner  # noqa: E402
from model.DeepMusic import DeepMusic_Encoder  # noqa: E402
from model.MetaEmbedding import MetaEmbedding_Learner  # noqa: E402
from model.MTPR import MTPR_Learner  # noqa: E402
from model.CLCRec import CLCRec_Learner  # noqa: E402

from metric import ndcg  # noqa: E402
from warm_model.bprmf import BPRMF  # noqa: E402
import utils  # noqa: E402


def make_data(para_dict, item_content, train_pairs):
    user_num = int(para_dict["user_num"])
    item_num = int(para_dict["item_num"])
    user_pos = build_user_pos(train_pairs)
    training_set_uid = np.empty(user_num, dtype=object)
    for u in range(user_num):
        training_set_uid[u] = set(user_pos.get(u, set()))
    return SimpleNamespace(
        user_num=user_num,
        item_num=item_num,
        user={u: u for u in range(user_num)},
        item={i: i for i in range(item_num)},
        training_data=[(int(u), int(i)) for u, i in train_pairs],
        training_set_u={u: set(user_pos.get(u, set())) for u in range(user_num)},
        training_set_uid=training_set_uid,
        mapped_item_content=item_content.detach().cpu().numpy(),
        item_content_dim=int(item_content.shape[1]),
        mapped_cold_item_idx=np.asarray(para_dict["cold_item"], dtype=np.int64),
        mapped_warm_item_idx=np.asarray(para_dict["warm_item"], dtype=np.int64),
    )


def write_current_backbone(tag, backbone_type, user_emb, item_emb):
    emb_dir = COLDREC_ROOT / "emb"
    emb_dir.mkdir(exist_ok=True)
    torch.save(user_emb.detach().cpu(), emb_dir / f"{tag}_cold_item_{backbone_type}_user_emb.pt")
    torch.save(item_emb.detach().cpu(), emb_dir / f"{tag}_cold_item_{backbone_type}_item_emb.pt")


class ColdRecWrapper(torch.nn.Module):
    def __init__(self, method, learner, args):
        super().__init__()
        self.method = method
        self.learner = learner
        self.args = args

    def loss(self, users, pos_items, neg_items, reg):
        if self.method == "DropoutNet":
            pos_score = self.learner.pair_score(users, pos_items)
            neg_score = self.learner.pair_score(users, neg_items)
            target = torch.cat((pos_score, neg_score), dim=0)
            pos_pred = self.learner.deepcf_forward(users, pos_items, is_drop=True)
            neg_pred = self.learner.deepcf_forward(users, neg_items, is_drop=True)
            pred = torch.cat((pos_pred, neg_pred), dim=0)
            return F.mse_loss(pred, target)
        if self.method == "Heater":
            pos_score = self.learner.pair_score(users, pos_items)
            neg_score = self.learner.pair_score(users, neg_items)
            target = torch.cat((pos_score, neg_score), dim=0)
            pos_pred, diff1 = self.learner.heater_encoder_forward(users, pos_items)
            neg_pred, diff2 = self.learner.heater_encoder_forward(users, neg_items)
            pred = torch.cat((pos_pred, neg_pred), dim=0)
            return F.mse_loss(pred, target) + diff1 + diff2
        if self.method == "DeepMusic":
            _, rec_item_emb = self.learner()
            pos_item_emb = rec_item_emb[pos_items]
            pos_item_content_emb = self.learner.generate_item_emb(pos_items)
            return mse_loss(pos_item_emb, pos_item_content_emb) + l2_reg_loss(reg, pos_item_content_emb)
        if self.method == "MetaEmb":
            batch_users = torch.cat([users, users], dim=0)
            batch_items = torch.cat([pos_items, neg_items], dim=0)
            targets = torch.cat(
                [torch.ones_like(pos_items, dtype=torch.float32), torch.zeros_like(neg_items, dtype=torch.float32)],
                dim=0,
            )
            y_a = self.learner(batch_users, batch_items, meta_ID_emb=None, warm_or_cold="cold")
            meta_id_emb = self.learner.meta_ID_emb
            loss_a = torch.mean(F.binary_cross_entropy_with_logits(y_a, targets))
            y_b = self.learner(
                batch_users,
                batch_items,
                cold_loss_a=loss_a,
                meta_ID_emb=meta_id_emb,
                warm_or_cold="cold",
            )
            loss_b = torch.mean(F.binary_cross_entropy_with_logits(y_b, targets))
            return loss_a * self.args.alpha + loss_b * (1.0 - self.args.alpha)
        raise ValueError(self.method)

    def embeddings_for_eval(self, cold_items):
        if self.method == "DropoutNet" and int(getattr(self.args, "zero_cold_id_input", 0)):
            user_emb = self.learner.embedding_dict["user_emb"]
            item_emb = self.learner.embedding_dict["item_emb"].clone()
            cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_emb.device)
            item_emb[cold_t] = torch.zeros_like(item_emb[cold_t])
            item_content = self.learner.item_content if self.args.cold_object == "item" else None
            user_content = self.learner.user_content if self.args.cold_object != "item" else None
            u_out, i_out = self.learner.deepcf_encoder.encode(user_emb, item_emb, user_content, item_content)
            return u_out, i_out, None
        if self.method == "Heater" and int(getattr(self.args, "zero_cold_id_input", 0)):
            user_emb = self.learner.embedding_dict["user_emb"]
            item_emb = self.learner.embedding_dict["item_emb"].clone()
            cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_emb.device)
            item_emb[cold_t] = torch.zeros_like(item_emb[cold_t])
            item_content = self.learner.item_content if self.args.cold_object == "item" else None
            user_content = self.learner.user_content if self.args.cold_object != "item" else None
            u_out, i_out, _, _ = self.learner.heater_encoder.encode(user_emb, item_emb, user_content, item_content)
            return u_out, i_out, None
        if self.method in ("DropoutNet", "Heater"):
            return (*self.learner(), None)
        if self.method == "DeepMusic":
            user_emb, item_emb = self.learner()
            item_out = item_emb.clone()
            cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
            item_out[cold_t] = self.learner.generate_item_emb(cold_t)
            return user_emb, item_out, None
        if self.method == "MetaEmb":
            user_emb, item_emb = self.learner.get_all_embs()
            item_out = item_emb.clone()
            cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
            item_out[cold_t] = self.learner.get_cold_embs(cold_t)
            return user_emb, item_out, None
        raise ValueError(self.method)


class MTPRWrapper(torch.nn.Module):
    def __init__(self, learner):
        super().__init__()
        self.learner = learner

    def embeddings_for_eval(self, cold_items):
        user_emb, item_emb = self.learner()
        item_out = item_emb.clone()
        cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
        if len(cold_t) > 0 and self.learner.args.cold_object == "item":
            item_out[cold_t] = self.learner.trf(self.learner.zimg_item(cold_t), self.learner.wei)
        return user_emb, item_out, None


class CLCRecWrapper(torch.nn.Module):
    def __init__(self, learner):
        super().__init__()
        self.learner = learner

    def embeddings_for_eval(self, cold_items):
        user_emb, item_emb, cold_item_emb = self.learner.get_all_embs()
        item_out = item_emb.clone()
        cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
        if len(cold_t) > 0 and hasattr(self.learner, "encode_selected_items"):
            item_out[cold_t] = self.learner.encode_selected_items(cold_t)
        else:
            cold_targets = getattr(self.learner.data, "mapped_cold_item_idx", cold_items)
            cold_t = torch.as_tensor(cold_targets, dtype=torch.long, device=item_out.device)
            item_out[cold_t] = cold_item_emb
        return user_emb, item_out, None


class CLCRecOfficialStyle(torch.nn.Module):
    """Official CLCRec objective adapted to a fixed warm backbone."""

    def __init__(self, user_emb, item_emb, item_content, args):
        super().__init__()
        self.register_buffer("user_emb", user_emb.detach().clone())
        self.register_buffer("item_emb", item_emb.detach().clone())
        self.register_buffer("item_content", item_content.detach().clone())
        self.args = args
        self.num_sample = float(getattr(args, "clc_num_sample", 0.5))
        dim = int(item_emb.shape[1])
        content_dim = int(item_content.shape[1])
        hidden = int(getattr(args, "clc_hidden", 256))
        self.encoder_layer1 = torch.nn.Linear(content_dim, hidden)
        self.encoder_layer2 = torch.nn.Linear(hidden, dim)

    def encode_selected_items(self, item_ids):
        feature = self.item_content[item_ids]
        feature = F.leaky_relu(self.encoder_layer1(feature))
        return self.encoder_layer2(feature)

    def loss_contrastive(self, tensor_anchor, tensor_all):
        n_neg = int(self.args.num_neg)
        temp = float(self.args.temp_value)
        all_score = torch.exp(torch.sum(tensor_anchor * tensor_all, dim=1) / temp).view(-1, 1 + n_neg)
        pos_score = all_score[:, 0]
        denom = torch.sum(all_score, dim=1)
        return (-torch.log(pos_score / (denom + 1e-12) + 1e-12)).mean()

    def loss(self, user_tensor, item_tensor):
        n_neg = int(self.args.num_neg)
        pos_item_tensor = item_tensor[:, 0].unsqueeze(1)
        pos_item_tensor = pos_item_tensor.repeat(1, 1 + n_neg).view(-1)
        user_tensor = user_tensor.view(-1)
        item_tensor = item_tensor.view(-1)

        all_item_feat = self.encode_selected_items(item_tensor)
        user_embedding = self.user_emb[user_tensor]
        pos_item_embedding = self.item_emb[pos_item_tensor]
        all_item_embedding = self.item_emb[item_tensor]

        head_feat = F.normalize(all_item_feat, dim=1)
        head_embed = F.normalize(pos_item_embedding, dim=1)

        all_item_input = all_item_embedding.clone()
        sample_n = int(all_item_embedding.size(0) * self.num_sample)
        if sample_n > 0:
            rand_index = torch.randint(all_item_embedding.size(0), (sample_n,), device=all_item_embedding.device)
            all_item_input[rand_index] = all_item_feat[rand_index].clone()

        contrastive_loss_1 = self.loss_contrastive(head_embed, head_feat)
        contrastive_loss_2 = self.loss_contrastive(user_embedding, all_item_input)
        reg_loss = (
            torch.sqrt((user_embedding**2).sum(1)).mean()
            + torch.sqrt((all_item_embedding**2).sum(1)).mean()
        ) / 2
        return (
            contrastive_loss_1 * float(self.args.lr_lambda)
            + contrastive_loss_2 * (1.0 - float(self.args.lr_lambda))
            + float(self.args.reg) * reg_loss
        )

    def embeddings_for_eval(self, cold_items):
        item_out = self.item_emb.clone()
        cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
        item_out[cold_t] = self.encode_selected_items(cold_t)
        return self.user_emb, item_out, None


class DeepMusicOfficialStyle(torch.nn.Module):
    """DeepMusic-style content-to-latent-factor model for cold item ranking."""

    def __init__(self, user_emb, item_emb, item_content, args):
        super().__init__()
        self.register_buffer("user_emb", user_emb.detach().clone())
        self.register_buffer("item_emb", item_emb.detach().clone())
        self.register_buffer("item_content", item_content.detach().clone())
        self.args = args
        dim = int(item_emb.shape[1])
        content_dim = int(item_content.shape[1])
        hidden = int(getattr(args, "deepmusic_hidden", 0))
        if hidden <= 0:
            hidden = 2 * dim
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(content_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, dim),
        )

    def generate_item_emb(self, item_ids):
        return self.encoder(self.item_content[item_ids])

    def loss(self, users, pos_items, neg_items, reg):
        user_emb = self.user_emb[users]
        pos_teacher = self.item_emb[pos_items]
        neg_teacher = self.item_emb[neg_items]
        pos_gen = self.generate_item_emb(pos_items)
        neg_gen = self.generate_item_emb(neg_items)

        mse = F.mse_loss(pos_gen, pos_teacher)
        if float(getattr(self.args, "deepmusic_neg_mse", 0.0)) > 0:
            mse = mse + float(self.args.deepmusic_neg_mse) * F.mse_loss(neg_gen, neg_teacher)

        pos_score = torch.sum(user_emb * pos_gen, dim=1)
        neg_score = torch.sum(user_emb * neg_gen, dim=1)
        rank_loss = -torch.log(1e-6 + torch.sigmoid(pos_score - neg_score)).mean()

        teacher_pos_score = torch.sum(user_emb * pos_teacher, dim=1)
        teacher_neg_score = torch.sum(user_emb * neg_teacher, dim=1)
        distill = F.mse_loss(pos_score, teacher_pos_score) + F.mse_loss(neg_score, teacher_neg_score)

        return (
            float(self.args.deepmusic_mse_weight) * mse
            + float(self.args.deepmusic_rank_weight) * rank_loss
            + float(self.args.deepmusic_score_weight) * distill
            + l2_reg_loss(reg, pos_gen, neg_gen)
        )

    def embeddings_for_eval(self, cold_items):
        item_out = self.item_emb.clone()
        cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
        item_out[cold_t] = self.generate_item_emb(cold_t)
        return self.user_emb, item_out, None


class FastCLCRecLearner(CLCRec_Learner):
    def encode_selected_items(self, item_tensor):
        feature = self.item_content[item_tensor]
        feature = F.leaky_relu(self.encoder_layer1(feature))
        return self.encoder_layer2(feature)

    def forward(self, user_tensor, item_tensor):
        pos_item_tensor = item_tensor[:, 0].unsqueeze(1)
        pos_item_tensor = pos_item_tensor.repeat(1, 1 + self.args.num_neg).view(-1, 1).squeeze()

        user_tensor = user_tensor.view(-1, 1).squeeze()
        item_tensor = item_tensor.view(-1, 1).squeeze()

        all_item_feat = self.encode_selected_items(item_tensor)
        user_embedding = self.embedding_dict["user_emb"][user_tensor]
        pos_item_embedding = self.embedding_dict["item_emb"][pos_item_tensor]
        all_item_embedding = self.embedding_dict["item_emb"][item_tensor]

        head_feat = F.normalize(all_item_feat, dim=1)
        head_embed = F.normalize(pos_item_embedding, dim=1)

        all_item_input = all_item_embedding.clone()
        rand_index = torch.randint(all_item_embedding.size(0), (int(all_item_embedding.size(0) * self.num_sample),)).to(
            self.device
        )
        all_item_input[rand_index] = all_item_feat[rand_index].clone()

        contrastive_loss_1 = self.loss_contrastive(head_embed, head_feat, self.args.temp_value)
        contrastive_loss_2 = self.loss_contrastive(user_embedding, all_item_input, self.args.temp_value)
        reg_loss = ((torch.sqrt((user_embedding**2).sum(1))).mean() + (torch.sqrt((all_item_embedding**2).sum(1))).mean()) / 2
        return contrastive_loss_1 * self.args.lr_lambda + contrastive_loss_2 * (1 - self.args.lr_lambda), reg_loss


def sample_clc_batches(train_pairs, user_pos, warm_items, batch_size, num_neg, strict_neg_check=False):
    warm_items = np.asarray(warm_items, dtype=np.int64)
    order = np.random.permutation(len(train_pairs))
    for beg in range(0, len(order), batch_size):
        idx = order[beg : beg + batch_size]
        users = train_pairs[idx, 0].astype(np.int64)
        pos_items = train_pairs[idx, 1].astype(np.int64)
        user_mat = np.repeat(users[:, None], 1 + num_neg, axis=1)
        item_mat = np.empty((len(users), 1 + num_neg), dtype=np.int64)
        item_mat[:, 0] = pos_items
        negs = np.random.choice(warm_items, size=(len(users), num_neg), replace=True)
        if strict_neg_check:
            for row, u in enumerate(users):
                used = user_pos.get(int(u), set())
                if not used:
                    continue
                bad = np.fromiter((int(x) in used for x in negs[row]), dtype=bool, count=num_neg)
                while bad.any():
                    negs[row, bad] = np.random.choice(warm_items, size=int(bad.sum()), replace=True)
                    bad = np.fromiter((int(x) in used for x in negs[row]), dtype=bool, count=num_neg)
        item_mat[:, 1:] = negs
        yield user_mat, item_mat


class OfficialStyleMetaEmbedding(torch.nn.Module):
    """MetaEmbedding adapted to zero-observation item cold-start ranking."""

    def __init__(self, user_emb, item_emb, item_content, args):
        super().__init__()
        self.register_buffer("user_emb", user_emb.detach().clone())
        self.register_buffer("item_emb", item_emb.detach().clone())
        self.register_buffer("item_content", item_content.detach().clone())
        self.args = args
        dim = int(user_emb.shape[1])
        content_dim = int(item_content.shape[1])
        hidden = int(getattr(args, "metaemb_hidden", 0))
        if hidden > 0:
            self.generator = torch.nn.Sequential(
                torch.nn.Linear(content_dim, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, dim),
            )
        else:
            self.generator = torch.nn.Linear(content_dim, dim)
        self.output_scale = float(getattr(args, "metaemb_output_scale", 5.0))

    def generate_meta_emb(self, item_ids):
        return self.generator(self.item_content[item_ids]) / self.output_scale

    def item_user_bce(self, item_emb, pos_users, neg_users):
        pos_user_emb = self.user_emb[pos_users]
        neg_user_emb = self.user_emb[neg_users]
        pos_logits = torch.sum(pos_user_emb * item_emb.unsqueeze(1), dim=-1)
        neg_logits = torch.sum(neg_user_emb * item_emb.unsqueeze(1), dim=-1)
        logits = torch.cat([pos_logits.reshape(-1), neg_logits.reshape(-1)], dim=0)
        labels = torch.cat([torch.ones_like(pos_logits).reshape(-1), torch.zeros_like(neg_logits).reshape(-1)], dim=0)
        return F.binary_cross_entropy_with_logits(logits, labels)

    def meta_loss(self, item_ids, support_pos, support_neg, query_pos, query_neg):
        init_emb = self.generate_meta_emb(item_ids)
        support_loss = self.item_user_bce(init_emb, support_pos, support_neg)
        create_graph = not bool(getattr(self.args, "metaemb_first_order", 0))
        grad = torch.autograd.grad(support_loss, init_emb, create_graph=create_graph, retain_graph=True)[0]
        cold_lr = float(getattr(self.args, "metaemb_cold_lr", self.args.lr / 10.0))
        adapted_emb = init_emb - cold_lr * grad
        query_loss = self.item_user_bce(adapted_emb, query_pos, query_neg)
        return self.args.alpha * support_loss + (1.0 - self.args.alpha) * query_loss

    def embeddings_for_eval(self, cold_items):
        item_out = self.item_emb.clone()
        cold_t = torch.as_tensor(cold_items, dtype=torch.long, device=item_out.device)
        item_out[cold_t] = self.generate_meta_emb(cold_t)
        return self.user_emb, item_out, None


def build_item_pos(train_pairs, item_ids):
    item_pos = {int(i): [] for i in item_ids}
    for user, item in train_pairs:
        item = int(item)
        if item in item_pos:
            item_pos[item].append(int(user))
    item_pos = {item: np.asarray(users, dtype=np.int64) for item, users in item_pos.items() if len(users) > 0}
    item_pos_sets = {item: set(users.tolist()) for item, users in item_pos.items()}
    return item_pos, item_pos_sets


def sample_metaembedding_tasks(item_pos, item_pos_sets, user_num, episode_items, support_size, query_size):
    candidate_items = np.asarray(list(item_pos.keys()), dtype=np.int64)
    np.random.shuffle(candidate_items)
    total = int(support_size) + int(query_size)
    for beg in range(0, len(candidate_items), episode_items):
        items = candidate_items[beg : beg + episode_items]
        if len(items) == 0:
            continue
        support_pos = np.empty((len(items), support_size), dtype=np.int64)
        query_pos = np.empty((len(items), query_size), dtype=np.int64)
        support_neg = np.empty((len(items), support_size), dtype=np.int64)
        query_neg = np.empty((len(items), query_size), dtype=np.int64)
        for row, item in enumerate(items):
            positives = item_pos[int(item)]
            replace = len(positives) < total
            sampled_pos = np.random.choice(positives, size=total, replace=replace)
            support_pos[row] = sampled_pos[:support_size]
            query_pos[row] = sampled_pos[support_size:]

            blocked = item_pos_sets[int(item)]
            neg = np.random.randint(0, user_num, size=total, dtype=np.int64)
            bad = np.fromiter((int(u) in blocked for u in neg), dtype=bool, count=total)
            while bad.any():
                neg[bad] = np.random.randint(0, user_num, size=int(bad.sum()), dtype=np.int64)
                bad = np.fromiter((int(u) in blocked for u in neg), dtype=bool, count=total)
            support_neg[row] = neg[:support_size]
            query_neg[row] = neg[support_size:]
        yield items, support_pos, support_neg, query_pos, query_neg


def train_metaemb_official_style(model, args, para_dict, train_pairs, excludes, logger):
    item_pos, item_pos_sets = build_item_pos(train_pairs, para_dict["warm_item"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    best_metric = -1.0
    best_state = None
    early = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        n_batch = 0
        for item_np, s_pos_np, s_neg_np, q_pos_np, q_neg_np in sample_metaembedding_tasks(
            item_pos,
            item_pos_sets,
            int(para_dict["user_num"]),
            int(args.metaemb_episode_items),
            int(args.metaemb_support),
            int(args.metaemb_query),
        ):
            items = torch.as_tensor(item_np, dtype=torch.long, device=args.device)
            support_pos = torch.as_tensor(s_pos_np, dtype=torch.long, device=args.device)
            support_neg = torch.as_tensor(s_neg_np, dtype=torch.long, device=args.device)
            query_pos = torch.as_tensor(q_pos_np, dtype=torch.long, device=args.device)
            query_neg = torch.as_tensor(q_neg_np, dtype=torch.long, device=args.device)
            optimizer.zero_grad()
            loss = model.meta_loss(items, support_pos, support_neg, query_pos, query_neg)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            n_batch += 1

        val = evaluate_validation(model, args, para_dict, excludes)
        logger.logging(
            "Epo%d(%d/%d) loss:%.4f|val_%s_ndcg:%.4f|Best:%.4f|"
            % (epoch, early, args.patience, total_loss / max(n_batch, 1), args.valid_type, val, best_metric)
        )
        if val > best_metric:
            best_metric = val
            best_state = copy.deepcopy(model.state_dict())
            early = 0
        else:
            early += 1
        if early >= args.patience:
            logger.logging(f"Early stopping at epoch {epoch + 1}.")
            break
    if best_state is not None:
        model.load_state_dict(best_state)


def build_excludes(args, para_dict):
    return {
        "val_cold": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict["cold_val_user"][: args.n_test_user],
            para_dict["cold_val_user_nb"],
            args.test_batch_us,
        ),
        "val_hybrid": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict["hybrid_val_user"][: args.n_test_user],
            para_dict["hybrid_val_user_nb"],
            args.test_batch_us,
        ),
        "val_warmup": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict.get("warmup_val_user", np.array([], dtype=np.int64))[: args.n_test_user],
            para_dict.get("warmup_val_user_nb", np.array([], dtype=object)),
            args.test_batch_us,
        ),
        "test_warm": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict["warm_test_user"][: args.n_test_user],
            para_dict["warm_test_user_nb"],
            args.test_batch_us,
        ),
        "test_cold": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict["cold_test_user"][: args.n_test_user],
            para_dict["cold_test_user_nb"],
            args.test_batch_us,
        ),
        "test_hybrid": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict["hybrid_test_user"][: args.n_test_user],
            para_dict["hybrid_test_user_nb"],
            args.test_batch_us,
        ),
        "test_warmup": utils.get_exclude_pair_count(
            para_dict["pos_user_nb"],
            para_dict.get("warmup_test_user", np.array([], dtype=np.int64))[: args.n_test_user],
            para_dict.get("warmup_test_user_nb", np.array([], dtype=object)),
            args.test_batch_us,
        ),
    }


def full_test_user_count(para_dict):
    keys = ["cold_test_user", "warmup_test_user", "warm_test_user", "hybrid_test_user"]
    return max(len(para_dict.get(key, [])) for key in keys)


def pack_result(result, k):
    return {
        f"precision@{k}": float(result["precision"][0]),
        f"recall@{k}": float(result["recall"][0]),
        f"ndcg@{k}": float(result["ndcg"][0]),
    }


def write_metrics_json(args, cold_res, warmup_res, warm_res, hybrid_res, logger):
    if not args.output:
        return
    k = int(args.Ks[0])
    payload = {
        "seed": int(args.seed),
        "method": args.method,
        "source": str(Path(__file__).resolve()),
        "dataset": args.dataset,
        "backbone_type": args.backbone_type,
        "device": str(args.device),
        "test": {
            "strict_cold": pack_result(cold_res, k),
            "warm": pack_result(warm_res, k),
            "overall": pack_result(hybrid_res, k),
        },
        "build_meta": {
            "metric_protocol": "top-k item ranking with Recall/NDCG",
            "eval_candidate_mode": os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower(),
            "cold_object": "item",
            "valid_type": args.valid_type,
            "n_test_user": int(args.n_test_user),
            "Ks": args.Ks,
            "factor_num": int(args.factor_num),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "reg": float(args.reg),
            "metaemb_episode_items": int(args.metaemb_episode_items),
            "metaemb_support": int(args.metaemb_support),
            "metaemb_query": int(args.metaemb_query),
            "metaemb_alpha": float(args.alpha),
            "metaemb_cold_lr": None if args.metaemb_cold_lr is None else float(args.metaemb_cold_lr),
            "metaemb_hidden": int(args.metaemb_hidden),
            "metaemb_output_scale": float(args.metaemb_output_scale),
            "metaemb_first_order": int(args.metaemb_first_order),
        },
    }
    if warmup_res is not None:
        payload["test"]["warmup"] = pack_result(warmup_res, k)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.logging(f"Saved ranking metrics JSON to {output}")


def as_array(value):
    if value is None:
        return np.asarray([], dtype=np.int64)
    if isinstance(value, np.ndarray):
        return value.astype(np.int64, copy=False).reshape(-1)
    return np.asarray(list(value), dtype=np.int64).reshape(-1)


def split_export_data(para_dict, split_name, masked_items):
    if split_name == "strict_cold":
        users = as_array(para_dict["cold_test_user"])
        neighbors = para_dict["cold_test_user_nb"]
    elif split_name == "warmup":
        users = as_array(para_dict.get("warmup_test_user", []))
        neighbors = para_dict.get("warmup_test_user_nb", np.empty(0, dtype=object))
    elif split_name == "warm":
        users = as_array(para_dict["warm_test_user"])
        neighbors = para_dict["warm_test_user_nb"]
    elif split_name == "overall":
        users = as_array(para_dict["hybrid_test_user"])
        neighbors = para_dict["hybrid_test_user_nb"]
    else:
        raise ValueError(split_name)

    pos_user_nb = para_dict["pos_user_nb"]
    gt_offsets = [0]
    gt_items = []
    exclude_rows = []
    exclude_cols = []
    for row_idx, user in enumerate(users.tolist()):
        gt = as_array(neighbors[int(user)])
        gt_set = set(gt.tolist())
        gt_items.extend(gt.tolist())
        gt_offsets.append(len(gt_items))
        positives = as_array(pos_user_nb[int(user)])
        if positives.size:
            excluded = [int(item) for item in positives.tolist() if int(item) not in gt_set]
            if excluded:
                exclude_rows.extend([row_idx] * len(excluded))
                exclude_cols.extend(excluded)
    return {
        "users": users.astype(np.int64),
        "gt_offsets": np.asarray(gt_offsets, dtype=np.int64),
        "gt_items": np.asarray(gt_items, dtype=np.int64),
        "exclude_rows": np.asarray(exclude_rows, dtype=np.int64),
        "exclude_cols": np.asarray(exclude_cols, dtype=np.int64),
        "masked_items": np.asarray(masked_items, dtype=np.int64),
    }


def export_score_bundle(args, model, para_dict, logger):
    if not args.score_output_npz:
        return
    strict_items = as_array(para_dict.get("strict_cold_item", para_dict.get("cold_item", [])))
    warmup_items = as_array(para_dict.get("warmup_item", []))
    warm_items = as_array(para_dict["warm_item"])
    cold_for_eval = np.unique(np.concatenate([strict_items, warmup_items]))
    user_emb, item_emb, _ = model.embeddings_for_eval(cold_for_eval)
    user_emb = user_emb.detach()
    item_emb = item_emb.detach()

    group_id = np.zeros(int(para_dict["item_num"]), dtype=np.int8)
    group_id[strict_items] = 1
    group_id[warmup_items] = 2
    group_id[warm_items] = 3
    split_masks = {
        "strict_cold": np.unique(np.concatenate([warm_items, warmup_items])).astype(np.int64),
        "warmup": np.unique(np.concatenate([warm_items, strict_items])).astype(np.int64),
        "warm": np.unique(np.concatenate([strict_items, warmup_items])).astype(np.int64),
        "overall": np.asarray([], dtype=np.int64),
    }
    split_names = ["strict_cold", "warmup", "warm", "overall"]
    arrays = {
        "group_id": group_id,
        "split_names": np.asarray(split_names, dtype=object),
    }

    with torch.no_grad():
        for split_name in split_names:
            data = split_export_data(para_dict, split_name, split_masks[split_name])
            users = data["users"]
            chunks = []
            for begin in range(0, len(users), args.test_batch_us):
                end = min(begin + args.test_batch_us, len(users))
                batch = torch.as_tensor(users[begin:end], dtype=torch.long, device=args.device)
                scores = user_emb[batch].matmul(item_emb.t()).detach().cpu().numpy().astype(np.float32)
                chunks.append(scores)
            arrays[f"{split_name}_scores"] = np.vstack(chunks) if chunks else np.empty((0, int(para_dict["item_num"])), dtype=np.float32)
            for key, value in data.items():
                arrays[f"{split_name}_{key}"] = value
            logger.logging(
                "Export scores split=%s users=%d gt_items=%d"
                % (split_name, len(users), len(data["gt_items"]))
            )

    meta = {
        "dataset": args.dataset,
        "method": args.method,
        "backbone_type": args.backbone_type,
        "seed": int(args.seed),
        "datadir": str(args.datadir),
        "source": str(Path(__file__).resolve()),
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True), dtype=object)
    output = Path(args.score_output_npz)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    logger.logging(f"Saved score bundle to {output}")


def train_standard(model, args, para_dict, train_pairs, user_pos, item_pool, excludes, logger):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    best_metric = -1.0
    best_state = None
    early = 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        n_batch = 0
        for users_np, pos_np, neg_np in sample_batches(train_pairs, user_pos, item_pool, args.batch_size):
            users = torch.as_tensor(users_np, dtype=torch.long, device=args.device)
            pos = torch.as_tensor(pos_np, dtype=torch.long, device=args.device)
            neg = torch.as_tensor(neg_np, dtype=torch.long, device=args.device)
            optimizer.zero_grad()
            loss = model.loss(users, pos, neg, args.reg)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            n_batch += 1
        val = evaluate_validation(model, args, para_dict, excludes)
        logger.logging(
            "Epo%d(%d/%d) loss:%.4f|val_%s_ndcg:%.4f|Best:%.4f|"
            % (epoch, early, args.patience, total / max(n_batch, 1), args.valid_type, val, best_metric)
        )
        if val > best_metric:
            best_metric = val
            best_state = copy.deepcopy(model.state_dict())
            early = 0
        else:
            early += 1
        if early >= args.patience:
            logger.logging(f"Early stopping at epoch {epoch + 1}.")
            break
    if best_state is not None:
        model.load_state_dict(best_state)


def train_mtpr(model, args, para_dict, train_pairs, user_pos, item_pool, excludes, logger):
    learner = model.learner
    lr1, _ = args.p_emb
    lr2, _ = args.p_ctx
    lr3, _ = args.p_proj
    optimizer = torch.optim.Adagrad([learner.P.weight, learner.Q.weight], lr=lr1)
    optimizer2 = torch.optim.Adam([learner.W, learner.weu], lr=lr2)
    optimizer3 = torch.optim.Adam([learner.wei], lr=lr3)
    best_metric = -1.0
    best_state = None
    early = 0
    for epoch in range(args.epochs):
        learner.train()
        total = 0.0
        n_batch = 0
        for users_np, pos_np, neg_np in sample_batches(train_pairs, user_pos, item_pool, args.batch_size):
            users = torch.as_tensor(users_np, dtype=torch.long, device=args.device)
            pos = torch.as_tensor(pos_np, dtype=torch.long, device=args.device)
            neg = torch.as_tensor(neg_np, dtype=torch.long, device=args.device)
            loss = learner.mtl_loss(users, pos, neg) + learner.regs(users, pos, neg)
            optimizer.zero_grad()
            optimizer2.zero_grad()
            optimizer3.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer2.step()
            optimizer3.step()
            total += float(loss.detach())
            n_batch += 1
        val = evaluate_validation(model, args, para_dict, excludes)
        logger.logging(
            "Epo%d(%d/%d) loss:%.4f|val_%s_ndcg:%.4f|Best:%.4f|"
            % (epoch, early, args.patience, total / max(n_batch, 1), args.valid_type, val, best_metric)
        )
        if val > best_metric:
            best_metric = val
            best_state = copy.deepcopy(learner.state_dict())
            early = 0
        else:
            early += 1
        if early >= args.patience:
            logger.logging(f"Early stopping at epoch {epoch + 1}.")
            break
    if best_state is not None:
        learner.load_state_dict(best_state)


def train_clc(model, args, para_dict, train_pairs, user_pos, excludes, logger):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_metric = -1.0
    best_state = None
    early = 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        n_batch = 0
        for users_np, items_np in sample_clc_batches(
            train_pairs, user_pos, para_dict["warm_item"], args.batch_size, args.num_neg, args.clc_strict_neg_check
        ):
            users = torch.as_tensor(users_np, dtype=torch.long, device=args.device)
            items = torch.as_tensor(items_np, dtype=torch.long, device=args.device)
            optimizer.zero_grad()
            loss = model.learner.loss(users, items)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            n_batch += 1
        val = evaluate_validation(model, args, para_dict, excludes)
        logger.logging(
            "Epo%d(%d/%d) loss:%.4f|val_%s_ndcg:%.4f|Best:%.4f|"
            % (epoch, early, args.patience, total / max(n_batch, 1), args.valid_type, val, best_metric)
        )
        if val > best_metric:
            best_metric = val
            best_state = copy.deepcopy(model.learner.state_dict())
            early = 0
        else:
            early += 1
        if early >= args.patience:
            logger.logging(f"Early stopping at epoch {epoch + 1}.")
            break
    if best_state is not None:
        model.learner.load_state_dict(best_state)


def train_clc_official_style(model, args, para_dict, train_pairs, user_pos, excludes, logger):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_metric = -1.0
    best_state = None
    early = 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        n_batch = 0
        for users_np, items_np in sample_clc_batches(
            train_pairs, user_pos, para_dict["warm_item"], args.batch_size, args.num_neg, args.clc_strict_neg_check
        ):
            users = torch.as_tensor(users_np, dtype=torch.long, device=args.device)
            items = torch.as_tensor(items_np, dtype=torch.long, device=args.device)
            optimizer.zero_grad()
            loss = model.loss(users, items)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            n_batch += 1
        val = evaluate_validation(model, args, para_dict, excludes)
        logger.logging(
            "Epo%d(%d/%d) loss:%.4f|val_%s_ndcg:%.4f|Best:%.4f|"
            % (epoch, early, args.patience, total / max(n_batch, 1), args.valid_type, val, best_metric)
        )
        if val > best_metric:
            best_metric = val
            best_state = copy.deepcopy(model.state_dict())
            early = 0
        else:
            early += 1
        if early >= args.patience:
            logger.logging(f"Early stopping at epoch {epoch + 1}.")
            break
    if best_state is not None:
        model.load_state_dict(best_state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "DropoutNet",
            "MTPR",
            "Heater",
            "CLCRec",
            "CLCRecOfficial",
            "DeepMusic",
            "DeepMusicOfficial",
            "MetaEmb",
            "MetaEmbOfficial",
        ],
    )
    parser.add_argument("--datadir", required=True)
    parser.add_argument("--backbone_type", default="GNN")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--factor_num", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reg", type=float, default=0.0001)
    parser.add_argument("--n_test_user", type=int, default=2000)
    parser.add_argument("--final_n_test_user", type=int, default=None)
    parser.add_argument("--test_batch_us", type=int, default=200)
    parser.add_argument("--n_jobs", type=int, default=4)
    parser.add_argument("--Ks", type=str, default="[20]")
    parser.add_argument("--valid_type", choices=["hybrid", "cold"], default="hybrid")
    parser.add_argument("--neg_pool", choices=["all", "warm"], default="all")
    parser.add_argument("--zero_cold_id_input", type=int, default=0)
    parser.add_argument("--n_dropout", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--n_expert", type=int, default=5)
    parser.add_argument("--dropoutnet_hidden1", type=int, default=200)
    parser.add_argument("--dropoutnet_hidden2", type=int, default=100)
    parser.add_argument("--heater_mlp_hidden", type=int, default=200)
    parser.add_argument("--num_neg", type=int, default=128)
    parser.add_argument("--clc_strict_neg_check", type=int, default=0)
    parser.add_argument("--clc_hidden", type=int, default=256)
    parser.add_argument("--clc_num_sample", type=float, default=0.5)
    parser.add_argument("--temp_value", type=float, default=2.0)
    parser.add_argument("--lr_lambda", type=float, default=0.5)
    parser.add_argument("--metaemb_episode_items", type=int, default=64)
    parser.add_argument("--metaemb_support", type=int, default=20)
    parser.add_argument("--metaemb_query", type=int, default=20)
    parser.add_argument("--metaemb_cold_lr", type=float, default=None)
    parser.add_argument("--metaemb_alpha", type=float, default=None)
    parser.add_argument("--metaemb_hidden", type=int, default=0)
    parser.add_argument("--metaemb_output_scale", type=float, default=5.0)
    parser.add_argument("--metaemb_first_order", type=int, default=0)
    parser.add_argument("--deepmusic_hidden", type=int, default=0)
    parser.add_argument("--deepmusic_mse_weight", type=float, default=1.0)
    parser.add_argument("--deepmusic_rank_weight", type=float, default=0.1)
    parser.add_argument("--deepmusic_score_weight", type=float, default=0.0)
    parser.add_argument("--deepmusic_neg_mse", type=float, default=0.0)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--score_output_npz", type=str, default=None)
    args = parser.parse_args()

    args.device = resolve_device(args.device)
    args.Ks = eval(args.Ks)
    if args.method == "MetaEmbOfficial":
        if args.metaemb_alpha is not None:
            args.alpha = args.metaemb_alpha
        elif "--alpha" not in sys.argv:
            args.alpha = 0.1
        if args.metaemb_cold_lr is None:
            args.metaemb_cold_lr = args.lr / 10.0
    if args.method == "CLCRecOfficial" and "--num_neg" not in sys.argv:
        args.num_neg = 1
    args.cold_object = "item"
    args.emb_size = args.factor_num
    args.backbone = args.backbone_type
    args.p_emb = [0.05, 0.0]
    args.p_ctx = [0.05, 0.01]
    args.p_proj = [0.05, 0.01]
    set_seed(args.seed)
    ndcg.init(args)
    logger = utils.Timer(name=args.method.lower())
    logger.logging(f"Using device: {args.device}")
    logger.logging(f"Args: {vars(args)}")

    data_path = Path(args.datadir) / args.dataset
    para_dict = pickle.load(open(data_path / "convert_dict.pkl", "rb"))
    item_content = torch.tensor(
        np.load(data_path / f"{args.dataset}_item_content.npy"), dtype=torch.float32, device=args.device
    )
    train_pairs = pd.read_csv(data_path / "warm_emb.csv", dtype=np.int64)[["user", "item"]].values
    user_pos = build_user_pos(train_pairs)
    item_pool = para_dict["item_array"] if args.neg_pool == "all" else para_dict["warm_item"]

    warm_args = SimpleNamespace(factor_num=args.factor_num, device=args.device)
    warm_model = BPRMF(para_dict["user_num"], para_dict["item_num"], warm_args).to(args.device)
    warm_model.load_state_dict(torch.load(data_path / f"{args.backbone_type}_backbone.pt", map_location=args.device))
    user_init = warm_model.user_embedding.weight.detach()
    item_init = warm_model.item_embedding.weight.detach()

    coldrec_tag = f"tpami_{args.dataset.lower()}"
    write_current_backbone(coldrec_tag, args.backbone_type, user_init, item_init)
    learner_args = copy.copy(args)
    learner_args.dataset = coldrec_tag
    data = make_data(para_dict, item_content, train_pairs)
    os.chdir(COLDREC_ROOT)

    if args.method == "DropoutNet":
        learner = DropoutNet_Learner(learner_args, data, args.factor_num, args.device).to(args.device)
        model = ColdRecWrapper(args.method, learner, learner_args).to(args.device)
        train_standard(model, args, para_dict, train_pairs, user_pos, item_pool, build_excludes(args, para_dict), logger)
    elif args.method == "Heater":
        learner = Heater_Learner(learner_args, data, args.factor_num, args.device).to(args.device)
        model = ColdRecWrapper(args.method, learner, learner_args).to(args.device)
        train_standard(model, args, para_dict, train_pairs, user_pos, item_pool, build_excludes(args, para_dict), logger)
    elif args.method == "DeepMusic":
        learner = DeepMusic_Encoder(learner_args, data, args.factor_num, args.device).to(args.device)
        model = ColdRecWrapper(args.method, learner, learner_args).to(args.device)
        train_standard(model, args, para_dict, train_pairs, user_pos, item_pool, build_excludes(args, para_dict), logger)
    elif args.method == "DeepMusicOfficial":
        model = DeepMusicOfficialStyle(user_init, item_init, item_content, args).to(args.device)
        train_standard(
            model,
            args,
            para_dict,
            train_pairs,
            user_pos,
            para_dict["warm_item"],
            build_excludes(args, para_dict),
            logger,
        )
    elif args.method == "MetaEmb":
        learner_args.alpha = args.alpha
        learner = MetaEmbedding_Learner(learner_args, data, args.factor_num, args.device, args.lr / 10.0).to(args.device)
        model = ColdRecWrapper(args.method, learner, learner_args).to(args.device)
        train_standard(model, args, para_dict, train_pairs, user_pos, item_pool, build_excludes(args, para_dict), logger)
    elif args.method == "MetaEmbOfficial":
        model = OfficialStyleMetaEmbedding(user_init, item_init, item_content, args).to(args.device)
        train_metaemb_official_style(model, args, para_dict, train_pairs, build_excludes(args, para_dict), logger)
    elif args.method == "MTPR":
        learner = MTPR_Learner(learner_args, data, args.factor_num, args.device).to(args.device)
        model = MTPRWrapper(learner).to(args.device)
        train_mtpr(model, args, para_dict, train_pairs, user_pos, item_pool, build_excludes(args, para_dict), logger)
    elif args.method == "CLCRec":
        learner_args.num_neg = args.num_neg
        learner_args.temp_value = args.temp_value
        learner_args.lr_lambda = args.lr_lambda
        learner_args.reg = args.reg
        learner = FastCLCRecLearner(learner_args, data, args.factor_num, args.device).to(args.device)
        model = CLCRecWrapper(learner).to(args.device)
        train_clc(model, args, para_dict, train_pairs, user_pos, build_excludes(args, para_dict), logger)
    elif args.method == "CLCRecOfficial":
        model = CLCRecOfficialStyle(user_init, item_init, item_content, args).to(args.device)
        train_clc_official_style(model, args, para_dict, train_pairs, user_pos, build_excludes(args, para_dict), logger)
    else:
        raise ValueError(args.method)

    if args.final_n_test_user is not None:
        final_n_test_user = args.final_n_test_user
        if final_n_test_user <= 0:
            final_n_test_user = full_test_user_count(para_dict)
        logger.logging(
            "Switching final evaluation n_test_user from %s to %s."
            % (args.n_test_user, final_n_test_user)
        )
        args.n_test_user = final_n_test_user

    excludes = build_excludes(args, para_dict)
    cold_res, warm_res, hybrid_res = evaluate_all(model, args, para_dict, item_content, excludes)
    warmup_res = evaluate_warmup(model, args, para_dict, excludes)
    logger.logging(
        "%s OOV result@%s: PRE, REC, NDCG: %.4f, %.4f, %.4f"
        % (args.method, args.Ks[0], cold_res["precision"][0], cold_res["recall"][0], cold_res["ndcg"][0])
    )
    if warmup_res is not None:
        logger.logging(
            "%s warmup result@%s: PRE, REC, NDCG: %.4f, %.4f, %.4f"
            % (
                args.method,
                args.Ks[0],
                warmup_res["precision"][0],
                warmup_res["recall"][0],
                warmup_res["ndcg"][0],
            )
        )
    logger.logging(
        "%s warm result@%s: PRE, REC, NDCG: %.4f, %.4f, %.4f"
        % (args.method, args.Ks[0], warm_res["precision"][0], warm_res["recall"][0], warm_res["ndcg"][0])
    )
    logger.logging(
        "%s hybrid result@%s: PRE, REC, NDCG: %.4f, %.4f, %.4f"
        % (args.method, args.Ks[0], hybrid_res["precision"][0], hybrid_res["recall"][0], hybrid_res["ndcg"][0])
    )
    write_metrics_json(args, cold_res, warmup_res, warm_res, hybrid_res, logger)
    export_score_bundle(args, model, para_dict, logger)


if __name__ == "__main__":
    main()
