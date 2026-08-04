"""
Created on Mar 1, 2020
Pytorch Implementation of LightGCN in
Xiangnan He et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

@author: Shuxian Bi (stanbi@mail.ustc.edu.cn),Jianbai Ye (gusye@mail.ustc.edu.cn)
Design Dataset here
Every dataset's index has to start at 0
"""
import os
from os.path import join
import sys
import torch
import numpy as np
import pandas as pd
import csv
from torch.utils.data import Dataset, DataLoader
from scipy.sparse import csr_matrix
import scipy.sparse as sp
import world
from world import cprint
import pickle
from time import time
import re


class BasicDataset(Dataset):
    def __init__(self):
        print("init dataset")

    @property
    def n_users(self):
        raise NotImplementedError

    @property
    def m_items(self):
        raise NotImplementedError

    @property
    def trainDataSize(self):
        raise NotImplementedError

    @property
    def testDict(self):
        raise NotImplementedError

    @property
    def allPos(self):
        raise NotImplementedError

    def getUserItemFeedback(self, users, items):
        raise NotImplementedError

    def getUserPosItems(self, users):
        raise NotImplementedError

    def getUserNegItems(self, users):
        """
        not necessary for large dataset
        it's stupid to return all neg items in super large dataset
        """
        raise NotImplementedError

    def getSparseGraph(self):
        """
        build a graph in torch.sparse.IntTensor.
        Details in NGCF's matrix form
        A =
            |I,   R|
            |R^T, I|
        """
        raise NotImplementedError


class Loader(BasicDataset):
    """
    Dataset type for pytorch \n
    Incldue graph information
    gowalla dataset
    """

    def __init__(self, config=world.config, path=None):
        # train or test
        cprint(f'loading [{path}]')
        self.split = config['A_split']
        self.folds = config['A_n_fold']
        self.mode_dict = {'train': 0, "test": 1}
        self.mode = self.mode_dict['train']
        self.n_user = 0
        self.m_item = 0
        train_file = path + '/warm_emb.csv'
        configured_extended_file = config.get('extended_file', 'predicted_cold_item_interaction.csv')
        if os.path.isabs(configured_extended_file):
            extended_file = configured_extended_file
        else:
            extended_file = join(path, configured_extended_file)
        standard_extended_file = 'predicted_cold_item_interaction.csv'
        configured_cache = config.get('graph_cache')
        if configured_cache:
            self.graph_cache_file = configured_cache
        elif os.path.basename(configured_extended_file) == standard_extended_file:
            self.graph_cache_file = 'fin_s_pre_adj_mat.npz'
        else:
            stem = os.path.splitext(os.path.basename(configured_extended_file))[0]
            safe_stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)
            self.graph_cache_file = f'fin_s_pre_adj_mat_{safe_stem}.npz'
        print(f"using simulated interaction file: {extended_file}")
        print(f"using graph cache file: {self.graph_cache_file}")
        #extended_file = path + '/top20.csv'
        test_file = path + '/warm_test.csv'
        n_user_item_file = path + '/n_user_item.pkl'
        self.para_dict = pickle.load(open(path + '/convert_dict.pkl', 'rb'))

        n_user_item = pickle.load(open(n_user_item_file, 'rb'))
        self.test_batch = config['test_u_batch_size']
        self.n_user = n_user_item['user']
        self.m_item = n_user_item['item']
        self.path = path
        trainUniqueUsers, trainItem, trainUser = [], [], []
        testUniqueUsers, testItem, testUser = [], [], []
        self.traindataSize = 0
        self.testDataSize = 0
        base_user_degree = np.zeros(self.n_user, dtype=np.float32)
        trainWeight = []
        base_item_degree = np.zeros(self.m_item, dtype=np.float32)
        base_pairs = set()

        with open(train_file) as f:
            for n, l in enumerate(f.readlines()):
                if len(l) > 0 and n > 0:
                    l = l.strip('\n').split(',')
                    user = int(l[0])
                    item = int(l[1])
                    if (user, item) in base_pairs:
                        continue
                    trainUser.append(user)
                    trainItem.append(item)
                    trainWeight.append(1.0)
                    trainUniqueUsers.append(user)
                    base_user_degree[user] += 1.0
                    base_item_degree[item] += 1.0
                    base_pairs.add((user, item))
                    self.traindataSize += 1

        # Add predicted interaction into training data
        rwft_weighted = bool(config.get('rwft_weighted', False))
        rwft_beta = float(config.get('rwft_beta', 1.0))
        if rwft_beta < 0:
            raise ValueError("RWFT beta must be non-negative")
        caga_target_object = config.get('caga_target_object', 'item')
        if caga_target_object not in ('user', 'item'):
            raise ValueError(f"Unsupported CAGA target object: {caga_target_object}")
        prob_column = config.get('sim_prob_column', 'probability')
        sim_weight_min = 1.0
        sim_weight_max = 0.0
        simulated_confidence = {}
        with open(extended_file, newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                reader = []
            for row in reader:
                if not row:
                    continue
                user = int(row.get('user', row.get('uid')))
                item = int(row.get('item', row.get('iid')))
                if not (0 <= user < self.n_user and 0 <= item < self.m_item):
                    raise ValueError(f"Simulated edge outside dataset vocabulary: {(user, item)}")
                raw_probability = row.get(prob_column, row.get('prob'))
                if raw_probability is None or str(raw_probability).strip() == '':
                    raise ValueError(
                        f"Simulated edge {(user, item)} is missing confidence column {prob_column!r}"
                    )
                probability = float(raw_probability)
                if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
                    raise ValueError(
                        f"Simulated edge {(user, item)} has invalid confidence {probability}"
                    )
                if (user, item) in base_pairs:
                    raise ValueError(
                        f"Simulated edge {(user, item)} duplicates an observed training interaction"
                    )
                pair = (user, item)
                simulated_confidence[pair] = max(
                    probability, simulated_confidence.get(pair, float('-inf'))
                )

        for (user, item), probability in sorted(simulated_confidence.items()):
            weight = rwft_beta * probability if rwft_weighted else 1.0
            if rwft_weighted:
                sim_weight_min = min(sim_weight_min, weight)
                sim_weight_max = max(sim_weight_max, weight)
            trainUser.append(user)
            trainItem.append(item)
            trainWeight.append(weight)
            trainUniqueUsers.append(user)
            self.traindataSize += 1
        if rwft_weighted:
            print(
                "using RWFT simulated-edge BPR weights: "
                f"beta={rwft_beta}, "
                f"sim_weight_range=[{sim_weight_min:.4f}, {sim_weight_max:.4f}]"
            )

        self._build_caga_neighborhoods(
            target_object=caga_target_object,
            base_pairs=base_pairs,
            simulated_confidence=simulated_confidence,
            base_user_degree=base_user_degree,
            base_item_degree=base_item_degree,
        )
        self.observed_train_by_user = [set() for _ in range(self.n_user)]
        for user, item in base_pairs:
            self.observed_train_by_user[user].add(item)

        self.trainUniqueUsers = np.array(set(trainUniqueUsers))
        self.trainUser = np.array(trainUser)
        self.trainItem = np.array(trainItem)
        self.trainWeight = np.array(trainWeight, dtype=np.float32)

        with open(test_file) as f:
            for n, l in enumerate(f.readlines()):
                if len(l) > 0 and n > 0:
                    l = l.strip('\n').split(',')
                    testUser.append(int(l[0]))
                    testItem.append(int(l[1]))
                    testUniqueUsers.append(int(l[0]))
                    self.testDataSize += 1
        self.testUniqueUsers = np.array(set(testUniqueUsers))
        self.testUser = np.array(testUser)
        self.testItem = np.array(testItem)

        self.Graph = None
        print(f"{self.trainDataSize} interactions for training")
        print(f"{self.testDataSize} interactions for testing")
        # print(f"{world.dataset} Sparsity : {(self.trainDataSize + self.testDataSize) / self.n_users / self.m_items}")

        # (users,items), bipartite graph
        # RWFT confidence is a BPR importance weight.  LightGCN propagates on
        # the selected augmented graph itself; confidence enters graph-aware
        # optimization through the separate CAGA attention objective.
        graph_data = np.ones(len(self.trainUser), dtype=np.float32)
        self.UserItemNet = csr_matrix((graph_data, (self.trainUser, self.trainItem)),
                                      shape=(self.n_user, self.m_item))
        self.TrainWeightNet = csr_matrix((self.trainWeight, (self.trainUser, self.trainItem)),
                                         shape=(self.n_user, self.m_item))
        self.users_D = np.array(self.UserItemNet.sum(axis=1)).squeeze()
        self.users_D[self.users_D == 0.] = 1
        self.items_D = np.array(self.UserItemNet.sum(axis=0)).squeeze()
        self.items_D[self.items_D == 0.] = 1.
        # pre-calculate
        self._allPos = self.getUserPosItems(list(range(self.n_user)))
        self.__testDict = self.__build_test()
        self.all_exclude_pair()

        print(f"{world.dataset} is ready to go")

    def _build_caga_neighborhoods(
        self,
        *,
        target_object,
        base_pairs,
        simulated_confidence,
        base_user_degree,
        base_item_degree,
    ):
        """Materialize padded T_e neighborhoods using training-visible edges."""

        if target_object == 'user':
            strict = self.para_dict.get(
                'strict_cold_user', self.para_dict.get('cold_user', np.array([], dtype=np.int64))
            )
            warmup = self.para_dict.get('warmup_user', np.array([], dtype=np.int64))
            max_target = self.n_user
            observed_degree = base_user_degree
        else:
            strict = self.para_dict.get(
                'strict_cold_item', self.para_dict.get('cold_item', np.array([], dtype=np.int64))
            )
            warmup = self.para_dict.get('warmup_item', np.array([], dtype=np.int64))
            max_target = self.m_item
            observed_degree = base_item_degree

        target_ids = np.asarray(
            sorted(set(np.asarray(strict, dtype=np.int64).tolist()) |
                   set(np.asarray(warmup, dtype=np.int64).tolist())),
            dtype=np.int64,
        )
        if np.any(target_ids < 0) or np.any(target_ids >= max_target):
            raise ValueError("CAGA target id is outside the dataset vocabulary")

        neighborhoods = {int(target): {} for target in target_ids.tolist()}
        for user, item in base_pairs:
            target = user if target_object == 'user' else item
            counterpart = item if target_object == 'user' else user
            if target in neighborhoods:
                neighborhoods[target][counterpart] = 1.0
        for (user, item), probability in simulated_confidence.items():
            target = user if target_object == 'user' else item
            counterpart = item if target_object == 'user' else user
            if target in neighborhoods and counterpart not in neighborhoods[target]:
                neighborhoods[target][counterpart] = float(probability)

        active_targets = [target for target in target_ids.tolist() if neighborhoods[target]]
        max_neighbors = max((len(neighborhoods[target]) for target in active_targets), default=0)
        neighbor_ids = np.zeros((len(active_targets), max_neighbors), dtype=np.int64)
        confidence = np.zeros((len(active_targets), max_neighbors), dtype=np.float32)
        mask = np.zeros((len(active_targets), max_neighbors), dtype=bool)
        for row_idx, target in enumerate(active_targets):
            entries = sorted(neighborhoods[target].items())
            for col_idx, (counterpart, score) in enumerate(entries):
                neighbor_ids[row_idx, col_idx] = counterpart
                confidence[row_idx, col_idx] = score
                mask[row_idx, col_idx] = True

        self.caga_target_object = target_object
        self.caga_target_ids = np.asarray(active_targets, dtype=np.int64)
        self.caga_neighbor_ids = neighbor_ids
        self.caga_confidence = confidence
        self.caga_neighbor_mask = mask
        self.caga_observed_degrees = observed_degree[self.caga_target_ids].astype(np.float32)
        print(
            "prepared CAGA augmented neighborhoods: "
            f"target={target_object}, active_targets={len(active_targets)}, "
            f"max_neighbors={max_neighbors}, observed_degree_source=train_graph"
        )

    @property
    def n_users(self):
        return self.n_user

    @property
    def m_items(self):
        return self.m_item

    @property
    def trainDataSize(self):
        return self.traindataSize

    @property
    def testDict(self):
        return self.__testDict

    @property
    def allPos(self):
        return self._allPos

    def _split_A_hat(self, A):
        A_fold = []
        fold_len = (self.n_users + self.m_items) // self.folds
        for i_fold in range(self.folds):
            start = i_fold * fold_len
            if i_fold == self.folds - 1:
                end = self.n_users + self.m_items
            else:
                end = (i_fold + 1) * fold_len
            A_fold.append(self._convert_sp_mat_to_sp_tensor(A[start:end]).coalesce().to(world.device))
        return A_fold

    def _convert_sp_mat_to_sp_tensor(self, X):
        coo = X.tocoo().astype(np.float32)
        row = torch.Tensor(coo.row).long()
        col = torch.Tensor(coo.col).long()
        index = torch.stack([row, col])
        data = torch.FloatTensor(coo.data)
        return torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))

    def getSparseGraph(self):
        print("loading adjacency matrix")
        if self.Graph is None:
            try:
                pre_adj_mat = sp.load_npz(join(self.path, self.graph_cache_file))
                print("successfully loaded...")
                norm_adj = pre_adj_mat
            except:
                print("generating adjacency matrix")
                s = time()
                R = self.UserItemNet.tocsr()
                adj_mat = sp.bmat(
                    [
                        [None, R],
                        [R.T, None],
                    ],
                    format="csr",
                    dtype=np.float32,
                )
                # adj_mat = adj_mat + sp.eye(adj_mat.shape[0])

                rowsum = np.array(adj_mat.sum(axis=1))
                d_inv = np.power(rowsum, -0.5).flatten()
                d_inv[np.isinf(d_inv)] = 0.
                d_mat = sp.diags(d_inv)

                norm_adj = d_mat.dot(adj_mat)
                norm_adj = norm_adj.dot(d_mat)
                norm_adj = norm_adj.tocsr()
                end = time()
                print(f"costing {end - s}s, saved norm_mat...")
                sp.save_npz(join(self.path, self.graph_cache_file), norm_adj)

            if self.split == True:
                self.Graph = self._split_A_hat(norm_adj)
                print("done split matrix")
            else:
                self.Graph = self._convert_sp_mat_to_sp_tensor(norm_adj)
                self.Graph = self.Graph.coalesce().to(world.device)
                print("don't split the matrix")
        return self.Graph

    def __build_test(self):
        """
        return:
            dict: {user: [items]}
        """
        test_data = {}
        for i, item in enumerate(self.testItem):
            user = self.testUser[i]
            if test_data.get(user):
                test_data[user].append(item)
            else:
                test_data[user] = [item]
        return test_data

    def getUserItemFeedback(self, users, items):
        """
        users:
            shape [-1]
        items:
            shape [-1]
        return:
            feedback [-1]
        """
        # print(self.UserItemNet[users, items])
        return np.array(self.UserItemNet[users, items]).astype('uint8').reshape((-1,))

    def getTrainPairWeights(self, users, items):
        weights = np.array(self.TrainWeightNet[users, items]).reshape((-1,))
        return weights.astype(np.float32)

    def getUserPosItems(self, users):
        posItems = []
        for user in users:
            posItems.append(self.UserItemNet[user].nonzero()[1])
        return posItems

    def getItemPosUsers(self, items):
        posUsers = []
        for item in items:
            posUsers.append(self.UserItemNet[:, item].nonzero()[0])
        return posUsers

    def get_exclude_pair_count(self, ts_user, ts_nei, batch):
        if len(ts_user) == 0:
            return [np.empty((0, 2), dtype=np.int64), [0]]

        exclude_pair_list = []
        exclude_count = [0]  # 每个 user 有多少 exclude pair
        for i, beg in enumerate(range(0, len(ts_user), batch)):
            end = min(beg + batch, len(ts_user))
            batch_user = ts_user[beg:end]
            batch_range = list(range(end - beg))
            batch_u_pair = tuple(zip(batch_user.tolist(), batch_range))  # (org_id, map_id)

            specialize_get_exclude_pair = lambda x: self.get_exclude_pair(x, ts_nei)
            exclude_pair = list(map(specialize_get_exclude_pair, batch_u_pair))
            if len(exclude_pair) > 0:
                exclude_pair = np.concatenate(exclude_pair, axis=0)
            else:
                exclude_pair = np.empty((0, 2), dtype=np.int64)

            exclude_pair_list.append(exclude_pair)
            exclude_count.append(exclude_count[i] + len(exclude_pair))

        if len(exclude_pair_list) > 0:
            exclude_pair_list = np.concatenate(exclude_pair_list, axis=0)
        else:
            exclude_pair_list = np.empty((0, 2), dtype=np.int64)
        return [exclude_pair_list, exclude_count]

    def get_exclude_pair(self, u_pair, ts_nei):
        # The paper's full-ranking protocol masks only observed training
        # positives. Validation interactions are never merged into the test
        # mask, and selected pseudo-edges are not treated as observed events.
        pos_item = np.asarray(
            sorted(self.observed_train_by_user[u_pair[0]]), dtype=np.int64
        )
        if len(pos_item) == 0:
            return np.empty((0, 2), dtype=np.int64)
        pos_user = np.array([u_pair[1]] * len(pos_item), dtype=np.int64)
        return np.stack([pos_user, pos_item], axis=1)

    def all_exclude_pair(self):
        self.exclude_val_warm = self.get_exclude_pair_count(self.para_dict['warm_val_user'],
                                                            self.para_dict['warm_val_user_nb'],
                                                            self.test_batch)
        self.exclude_val_cold = self.get_exclude_pair_count(self.para_dict['cold_val_user'],
                                                            self.para_dict['cold_val_user_nb'],
                                                            self.test_batch)
        self.exclude_val_warmup = self.get_exclude_pair_count(self.para_dict.get('warmup_val_user', np.array([], dtype=np.int32)),
                                                              self.para_dict.get('warmup_val_user_nb', np.array([], dtype=object)),
                                                              self.test_batch)
        self.exclude_val_overall = self.get_exclude_pair_count(self.para_dict['overall_val_user'],
                                                               self.para_dict['overall_val_user_nb'],
                                                               self.test_batch)
        self.exclude_test_warm = self.get_exclude_pair_count(self.para_dict['warm_test_user'],
                                                             self.para_dict['warm_test_user_nb'],
                                                             self.test_batch)
        self.exclude_test_cold = self.get_exclude_pair_count(self.para_dict['cold_test_user'],
                                                             self.para_dict['cold_test_user_nb'],
                                                             self.test_batch)
        self.exclude_test_warmup = self.get_exclude_pair_count(self.para_dict.get('warmup_test_user', np.array([], dtype=np.int32)),
                                                               self.para_dict.get('warmup_test_user_nb', np.array([], dtype=object)),
                                                               self.test_batch)
        self.exclude_test_overall = self.get_exclude_pair_count(self.para_dict['overall_test_user'],
                                                                self.para_dict['overall_test_user_nb'],
                                                                self.test_batch)

    def test_user_nb(self):
        return (
            self.para_dict['cold_test_user_nb'],
            self.para_dict.get('warmup_test_user_nb', np.array([], dtype=object)),
            self.para_dict['warm_test_user_nb'],
            self.para_dict['overall_test_user_nb'],
        )

    def test_user(self):
        return (
            self.para_dict['cold_test_user'],
            self.para_dict.get('warmup_test_user', np.array([], dtype=np.int32)),
            self.para_dict['warm_test_user'],
            self.para_dict['overall_test_user'],
        )

    def test_exclude(self):
        return self.exclude_test_cold, self.exclude_test_warmup, self.exclude_test_warm, self.exclude_test_overall

    def val_user_nb(self):
        return (
            self.para_dict['cold_val_user_nb'],
            self.para_dict.get('warmup_val_user_nb', np.array([], dtype=object)),
            self.para_dict['warm_val_user_nb'],
            self.para_dict['overall_val_user_nb'],
        )

    def val_user(self):
        return (
            self.para_dict['cold_val_user'],
            self.para_dict.get('warmup_val_user', np.array([], dtype=np.int32)),
            self.para_dict['warm_val_user'],
            self.para_dict['overall_val_user'],
        )

    def val_exclude(self):
        return self.exclude_val_cold, self.exclude_val_warmup, self.exclude_val_warm, self.exclude_val_overall

    def warm_cold_item(self):
        return self.para_dict['warm_item'], self.para_dict['cold_item']

    def eval_item_groups(self):
        warm_item = self.para_dict.get('warm_item', np.array([], dtype=np.int32))
        strict_cold_item = self.para_dict.get(
            'strict_cold_item',
            self.para_dict.get('cold_item', np.array([], dtype=np.int32)),
        )
        warmup_item = self.para_dict.get('warmup_item', np.array([], dtype=np.int32))
        return warm_item, strict_cold_item, warmup_item
