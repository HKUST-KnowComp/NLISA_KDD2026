import argparse
import json
import logging
import os
import os.path as osp
import random
from collections import defaultdict, OrderedDict
from typing import List
import copy
import os

import numpy as np
import networkx as nx
import scipy.sparse
import torch
import torch.nn.functional as F
import tqdm
import pickle
from torch import nn
from scipy.sparse import csc_matrix, diags, issparse
from src.structure import get_nbp_class

from src.pipeline import (LMPNNReasoner, GradientEFOReasoner, LogicalMPLayer,
                          Reasoner)
from src.language.foq import Atomic, Negation,Conjunction, ConjunctiveFormula, DisjunctiveFormula
from src.structure.knowledge_graph import KnowledgeGraph, kg_remove_node
from src.structure.knowledge_graph_index import KGIndex
from src.utils.data import QueryAnsweringSeqDataLoader_v2
from src.utils.class_util import Writer
from src.utils.data_util import RaggedBatch
from train_lmpnn import compute_evaluation_scores

# torch.autograd.set_detect_anomaly(True)

parser = argparse.ArgumentParser()
parser.add_argument("--sleep", type=int, default=0)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--device", type=str, default='cuda:0')
parser.add_argument("--data_folder", type=str, default='data/KG/FB15K')
parser.add_argument("--mode", type=str, default='test', choices=['valid', 'test'])
parser.add_argument("--e_norm", type=str, default='Godel', choices=['Godel', 'product'])
parser.add_argument("--c_norm", type=str, default='product', choices=['Godel', 'product'])
parser.add_argument("--max", type=int, default=10)
parser.add_argument("--data_type", type=str, default='BetaE', choices=['BetaE', 'EFO1', 'EFO1_l', 'EFO1_ex'])
# parser.add_argument("--formula", type=list, default=['((((r1(s1,e1))&(r2(e1,e2)))&(r3(s2,e2)))&(r4(e2,f1)))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f1)))', '(((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))', '((r1(s1,e1))&(r2(e1,f1)))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,f1)))&(r5(s2,f1)))', '((((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))&(r4(s3,f1)))', '((r1(s1,f1))&(r2(s2,f1)))', '((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f1)))&(r4(s2,f1)))', '(((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))', '((r1(s1,f1))&((r2(s2,e1))&(r3(e1,f1))))', '((((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))&((r4(s3,e2))&(r5(e2,f1))))', '(((((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,e2)))&(r4(e2,f1)))&(r5(s3,f1)))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(s2,e3)))&(r5(e3,f1)))', '((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,f1)))', '(((r1(s1,e1))&(r2(e1,f1)))&((r3(s2,e2))&(r4(e2,f1))))', '(r1(s1,f1))', '((((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))&((r4(s3,e2))&(r5(e2,f1))))', '((((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(s2,e3)))&(r5(s3,e3)))&(r6(e3,f1)))', '((((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))&(r4(s3,f1)))', '(((((r1(s1,e1))&(r2(s2,e1)))&(r3(s3,e1)))&(r4(e1,f1)))&((r5(s4,e2))&(r6(e2,f1))))', '(((r1(s1,f1))&(r2(s2,f1)))&((r3(s3,e1))&(r4(e1,f1))))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(s2,e2)))&(r4(s3,e2)))&(r5(e2,f1)))', '(((((r1(s1,e1))&(r2(s2,e1)))&(r3(s3,e1)))&(r4(e1,f1)))&(r5(s4,f1)))', '(((r1(s1,f1))&(r2(s2,f1)))&(r3(s3,f1)))', '((((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,e4)))&(r5(s2,e4)))&(r6(e4,f1)))'])
# parser.add_argument("--formula", type=list, default=['(r1(s1,f1))','((r1(s1,f1))&(r2(s2,f1)))', '(((r1(s1,f1))&(r2(s2,f1)))&(r3(s3,f1)))', '((((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))&((r4(s3,e4))&(r5(e4,f1))))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,f1)))&(r5(s2,f1)))', '((((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))&((r4(s3,f1))&(r5(f1,f1))))', '((((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,e4)))&(r5(s2,e4)))&(r6(e4,f1)))', '((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,f1)))',  '((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f1)))&(r4(s2,f1)))',  '(((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))', '(((((r1(s1,f1))&(r2(s2,f1)))&(r3(s3,f1)))&(r4(f1,f1)))&((r5(s4,e4))&(r6(e4,f1))))', '((((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))&(r4(s3,f1)))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f1)))', '((((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f1)))&(r4(s3,f1)))', '((((r1(s1,e1))&(r2(e1,e2)))&(r3(s2,e2)))&(r4(e2,f1)))', '(((r1(s1,e1))&(r2(e1,f1)))&((r3(s2,f1))&(r4(f1,f1))))', '(((((r1(s1,f1))&(r2(s2,f1)))&(r3(s3,f1)))&(r4(f1,f1)))&(r5(s4,f1)))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(s2,e3)))&(r5(e3,f1)))', '((r1(s1,f1))&((r2(s2,e2))&(r3(e2,f1))))', '(((((r1(s1,e1))&(r2(e1,e2)))&(r3(s2,e2)))&(r4(s3,e2)))&(r5(e2,f1)))', '((((r1(s1,e1))&(r2(s2,e1)))&(r4(e2,f1)))&(r5(s3,f1)))', '(((r1(s1,e1))&(r2(e1,f1)))&(r3(s2,f1)))', '((r1(s1,e1))&(r2(e1,f1)))', '(((r1(s1,f1))&(r2(s2,f1)))&((r3(s3,e3))&(r4(e3,f1))))',  '((((((r1(s1,e1))&(r2(e1,e3)))&(r3(e3,e3)))&(r4(s2,e3)))&(r5(s3,e3)))&(r6(e3,f1)))']) # "((r1(s1,e1))&(r3(e1,f)))|((r2(s2,e1))&(r3(e1,f)))", "(r1(s1,f))|(r2(s2,f))"
parser.add_argument("--formula", type=list, default=['r1(s1,f)', '(r1(s1,e1))&(r2(e1,f))', '(r1(s1,e1))&((r2(e1,e2))&(r3(e2,f)))', '(r1(s1,f))&(r2(s2,f))', '(r1(s1,f))&((r2(s2,f))&(r3(s3,f)))', '(r1(s1,e1))&((r2(s2,e1))&(r3(e1,f)))', '(r1(s1,e1))&((r2(e1,f))&(r3(s2,f)))', '(r1(s1,f))&(!(r2(s2,f)))''(r1(s1,e1))&((!(r2(s2,e1)))&(r3(e1,f)))', '(r1(s1,e1))&((r2(e1,f))&(!(r3(s2,f))))', 'r1(s1,e1)&!r2(e1,f)&r3(s2,f)', '(r1(s1,f))&(!(r2(s2,f)))','((r1(s1,f))&(r2(s2,f)))&(!(r3(s3,f)))', '((r1(s1,e1))&(!(r2(s2,e1))))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(s2,f)))',"((r1(s1,e1))&(r3(e1,f)))|((r2(s2,e1))&(r3(e1,f)))", "(r1(s1,f))|(r2(s2,f))"]) # "((r1(s1,e1))&(r3(e1,f)))|((r2(s2,e1))&(r3(e1,f)))", "(r1(s1,f))|(r2(s2,f))"
negation_list = ['(r1(s1,f))&(!(r2(s2,f)))', '((r1(s1,f))&(r2(s2,f)))&(!(r3(s3,f)))',
                 '((r1(s1,e1))&(!(r2(s2,e1))))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(s2,f)))',
                 '((r1(s1,e1))&(!(r2(e1,f))))&(r3(s2,f))']
m_list = ['((r1(s1,e1))&(r2(e1,f)))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(e1,f)))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f)))&(r4(e1,e2))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f)))&(r4(e2,f))', '(((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f)))&(r4(e1,f))']

lmpnn_config = {'FB15K-237':{'num_layers':1, 'hidden_dim':4096, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/FB15K-237/lmpnn-FB15K-237.ckpt' },
                'FB15K':{'num_layers':1, 'hidden_dim':8192, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/FB15K/lmpnn-FB15K.ckpt' },
                'NELL':{'num_layers':1, 'hidden_dim':8192, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/NELL/lmpnn-NELL.ckpt' }
            }

complex_config = {'FB15K-237':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/FB15K-237/FB15k-237-model-rank-1000-epoch-100-1602508358.pt', 'ex_ckpt': 'pretrain/FB15K-237/FB15K-237_best_valid.model'},#'ex_nbp/FB15K-237/FB15K-237_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model' },
                'FB15K':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/FB15K/FB15k-model-rank-1000-epoch-100-1602520745.pt', 'ex_ckpt': 'pretrain/FB15K/FB15K_best_valid.model'},#'ex_nbp/FB15K/FB15K_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model'},
                'NELL':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/NELL/NELL-model-rank-1000-epoch-100-1602499096.pt', 'ex_ckpt': 'pretrain/NELL/NELL_best_valid.model'},# 'ex_nbp/NELL/NELL_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model'},
                'FB400K':{'embedding_dim':200, 'margin':10, 'scale':1,'p':1, 'ckpt':'', 'ex_ckpt': 'pretrain/FB400K/FB400K_best_valid.model'},

            }
def avg_num(sum_metric, metric='re_mrr'):
    sum_score, sum_all = 0, 0
    for lstr in sum_metric:
        sum_score += sum_metric[lstr][metric] * sum_metric[lstr]['num_queries']
        sum_all += sum_metric[lstr]['num_queries']
    return sum_score / sum_all

def AddEdges4AtomicNegation(formula):
    if isinstance(formula, Atomic):
        lstr = f'{formula.relation}({formula.head.name},{formula.tail.name})'
        edges = [lstr]
        edges2atomic = {lstr: formula}
    elif isinstance(formula, Negation):
        lstr = f'!({formula.formula.relation}({formula.formula.head.name},{formula.formula.tail.name}))'
        edges = [lstr]
        edges2atomic = {lstr: formula.formula}
    return edges, edges2atomic

def AddEdges4ConjFormula(conj_formula):
    edges, edges2atomic = [], {}

    if isinstance(conj_formula, Atomic) or isinstance(conj_formula, Negation):
        sub_edges, sub_edges2atomic = AddEdges4AtomicNegation(conj_formula)
        edges.extend(sub_edges)
        edges2atomic.update(sub_edges2atomic)
    elif isinstance(conj_formula, Conjunction):
        for formula in conj_formula.formulas:
            sub_edges, sub_edges2atomic = AddEdges4ConjFormula(formula)
            edges.extend(sub_edges)
            edges2atomic.update(sub_edges2atomic)
    else:
        # if isinstance(conj_formula.formula, ConjunctiveFormula):
        #     for formula in conj_formula.formula.formulas:
        #         sub_edges, sub_edges2atomic = AddEdges4ConjFormula(formula)
        #         edges.extend(sub_edges)
        #         edges2atomic.update(sub_edges2atomic)
        # else:
                sub_edges, sub_edges2atomic = AddEdges4ConjFormula(conj_formula.formula)
                edges.extend(sub_edges)
                edges2atomic.update(sub_edges2atomic)

    return edges, edges2atomic

class ConjQueryGraph(nx.MultiGraph):
    def __init__(self, input_formula:ConjunctiveFormula, query_graph):
        super().__init__()
        self.edges, self.edge2atomic = AddEdges4ConjFormula(input_formula)
        self.edges_f = []
        for edge in self.edges:
            atomic = self.edge2atomic[edge]
            if atomic.negated is False:
                self.add_edge(atomic.head.name, atomic.tail.name, name=edge, type='positive')
            else:
                self.add_edge(atomic.head.name, atomic.tail.name, name=edge, type='negative')
            if 'f' in edge:
                self.edges_f.append(edge)
        self.name2node = query_graph.name2node
        self.node_dict = query_graph.node_dict
        self.node_grounded_entity_id_dict = query_graph.node_grounded_entity_id_dict

        self.edge_dict = query_graph.edge_dict
        self.edge_grounded_entity_id_dict = query_graph.node_grounded_entity_id_dict
        self.lstr = input_formula.lstr
        self.var_domain = {}

        shortest_path_dict = {}
        free_node = [node for node in self.node_dict if 'f' in node][0]
        for node in self.node_dict:
            if "e" in node:
                shortest_path_dict[node] = nx.shortest_path(self, node, free_node)
        self.ordering_e = sorted(shortest_path_dict, key=lambda x: len(shortest_path_dict[x]))


class QueryGraph(nx.MultiGraph):
    def __init__(self, input_formula:DisjunctiveFormula):
        super().__init__()
        index2name, index2edge = OrderedDict(), OrderedDict()
        c_num, e_num, f_num = 0, 0, 0
        for term in input_formula.term_dict:
            c_num += 1 if 's' in term else 0
            e_num += 1 if 'e' in term else 0
            f_num += 1 if 'f' in term else 0
        self.c_num, self.e_num, self.f_num = c_num, e_num, f_num

        for i in range(c_num):
            index2name[i] = 's' + str(i + 1)
        for j in range(e_num):
            index2name[c_num + j] = 'e' + str(j + 1 + c_num)
        for k in range(f_num):
            index2name[c_num + e_num + k] = 'f' + str(k + 1 + c_num + e_num)

        self.add_nodes_from(input_formula.term_dict.keys())
        self.name2node = {index2name[i]: i for i in index2name}
        self.node_dict = input_formula.term_dict
        self.node_grounded_entity_id_dict = input_formula.term_grounded_entity_id_dict

        self.edge_dict = input_formula.predicate_dict
        self.edge_grounded_entity_id_dict = input_formula.pred_grounded_relation_id_dict
        self.lstr = input_formula.lstr
        self.var_domain = {}
        self.var_assign = {}

        self.sub_conj_graphs, self.edges_f = [], []
        for conj_formula in input_formula.formula_list:
            conj_graph = ConjQueryGraph(conj_formula, self)
            self.sub_conj_graphs.append(conj_graph)
            self.edges_f.append(conj_graph.edges_f)

        self.edges, self.edge2atomic = [], {}
        for sub_graph in self.sub_conj_graphs:
            self.edges.extend(sub_graph.edges)
            self.edge2atomic.update(sub_graph.edge2atomic)

@torch.no_grad()
def compute_evaluation_scores(fof, batch_entity_rankings, metric, batch_entity_re_rankings=None):
    if 'f' in fof.hard_answer_list[0]:
        k = 'f'
    else:
        k = 'f1'
    for i, ranking in enumerate(torch.split(batch_entity_rankings, 1)):
        ranking = ranking.squeeze()
        if fof.hard_answer_list[i]:
            # [1, num_entities]
            hard_answers = torch.tensor(fof.hard_answer_list[i][k],
                                        device=batch_entity_rankings.device).squeeze()
            hard_answer_rank = ranking[hard_answers]
            re_hard_answer_rank = batch_entity_re_rankings[i][hard_answers]

            # remove better easy answers from its rankings
            if fof.easy_answer_list[i][k]:
                easy_answers = torch.tensor(fof.easy_answer_list[i][k],
                                            device=batch_entity_rankings.device).squeeze()
                easy_answer_rank = ranking[easy_answers].view(-1, 1)

                num_skipped_answers = torch.sum(
                    hard_answer_rank > easy_answer_rank, dim=0)
                pure_hard_ans_rank = hard_answer_rank - num_skipped_answers

                re_easy_answer_rank = batch_entity_re_rankings[i][easy_answers].view(-1, 1)
                re_num_skipped_answers = torch.sum(
                    re_hard_answer_rank > re_easy_answer_rank, dim=0)
                re_pure_hard_ans_rank = re_hard_answer_rank - re_num_skipped_answers
            else:
                pure_hard_ans_rank = hard_answer_rank.squeeze()
                re_pure_hard_ans_rank = re_hard_answer_rank.squeeze()

        else:
            pure_hard_ans_rank = ranking[
                torch.tensor(fof.easy_answer_list[i][k], device=nbp.device)]
            re_pure_hard_ans_rank = batch_entity_re_rankings[i][
                torch.tensor(fof.easy_answer_list[i][k], device=nbp.device)]

        # remove better hard answers from its ranking
        _reference_hard_ans_rank = pure_hard_ans_rank.reshape(-1, 1)
        num_skipped_answers = torch.sum(
            pure_hard_ans_rank > _reference_hard_ans_rank, dim=0
        )
        pure_hard_ans_rank -= num_skipped_answers.reshape(
            pure_hard_ans_rank.shape)

        _reference_re_hard_ans_rank = re_pure_hard_ans_rank.reshape(-1, 1)
        re_num_skipped_answers = torch.sum(
            re_pure_hard_ans_rank > _reference_re_hard_ans_rank, dim=0
        )
        re_pure_hard_ans_rank -= re_num_skipped_answers.reshape(
            re_pure_hard_ans_rank.shape)

        rr = (1 / (1+pure_hard_ans_rank)).detach().cpu().float().numpy()
        hit1 = (pure_hard_ans_rank < 1).detach().cpu().float().numpy()
        hit3 = (pure_hard_ans_rank < 3).detach().cpu().float().numpy()
        hit10 = (pure_hard_ans_rank < 10).detach().cpu().float().numpy()
        metric['mrr'].append(rr.mean())
        metric['hit1'].append(hit1.mean())
        metric['hit3'].append(hit3.mean())
        metric['hit10'].append(hit10.mean())

        rr = (1 / (1+re_pure_hard_ans_rank)).detach().cpu().float().numpy()
        hit1 = (re_pure_hard_ans_rank < 1).detach().cpu().float().numpy()
        hit3 = (re_pure_hard_ans_rank < 3).detach().cpu().float().numpy()
        hit10 = (re_pure_hard_ans_rank < 10).detach().cpu().float().numpy()
        metric['re_mrr'].append(rr.mean())
        metric['re_hit1'].append(hit1.mean())
        metric['re_hit3'].append(hit3.mean())
        metric['re_hit10'].append(hit10.mean())
    return metric

if __name__ == "__main__":
    args = parser.parse_args()
    print(args)

    if args.data_type == 'BetaE':
        formula_path = osp.join(args.data_folder, f'betae-{args.mode}-qaa.json')
        # formula_path = osp.join(args.data_folder, "400k_test_query.json")

    elif args.data_type == 'EFO1':
        formula_path = osp.join(args.data_folder, f'{args.mode}_real_EFO1_qaa.json')
    elif args.data_type == 'EFO1_l':
        formula_path = osp.join(args.data_folder, f'{args.mode}_1000_real_EFO1_qaa.json')
    elif args.data_type == 'EFO1_ex':
        formula_path = osp.join(args.data_folder, f'{args.mode}_type0007_EFO1ex_qaa.json')
    else:
        raise NotImplementedError
    kg = args.data_folder.split('/')[-1]
    kgidx = KGIndex.load(
    osp.join(args.data_folder, "kgindex.json"))
    train_kg = KnowledgeGraph.create(triple_files=f"{args.data_folder}/train_kg.tsv", kgindex=kgidx)
    test_dataloader = QueryAnsweringSeqDataLoader_v2(
        formula_path,
        # size_limit=args.batch_size * 1,
        # target_lstr=args.formula,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0)
    fof_list = test_dataloader.get_fof_list_no_shuffle()

    if kg in lmpnn_config:
        nbp = get_nbp_class('complex')(
                num_entities=kgidx.num_entities, 
                num_relations=kgidx.num_relations,
                embedding_dim=complex_config[kg]['embedding_dim'],
                p=complex_config[kg]['p'],
                margin=complex_config[kg]['margin'],
                scale=complex_config[kg]['scale'],
                device=args.device)
        lgnn_layer = LogicalMPLayer(hidden_dim=lmpnn_config[kg]['hidden_dim'],
                                        nbp=nbp,
                                        layers=lmpnn_config[kg]['num_layers'],
                                        eps=lmpnn_config[kg]['eps'],
                                        agg_func=lmpnn_config[kg]['agg_func'])

        if lmpnn_config[kg]['ckpt']:
                print("loading lmpnn model from", lmpnn_config[kg]['ckpt'])
                lgnn_layer.load_state_dict(torch.load(lmpnn_config[kg]['ckpt'], map_location='cpu'), strict=True)
        lgnn_layer.to(nbp.device)
    else:
        nbp = None
        lgnn_layer = None

    reasoner = LMPNNReasoner(nbp, lgnn_layer, depth_shift=0) # changed

    ex_nbp = get_nbp_class('excomplex')(
            num_entities=kgidx.num_entities,
            num_relations=kgidx.num_relations,
            embedding_dim=complex_config[kg]['embedding_dim'],
            p=complex_config[kg]['p'],
            margin=complex_config[kg]['margin'],
            scale=complex_config[kg]['scale'],
            device=args.device)
    if complex_config[kg]['ex_ckpt']:
        ex_nbp.load_state_dict(torch.load(complex_config[kg]['ex_ckpt'], map_location=args.device))
        ex_nbp.to(ex_nbp.device)
    # origin_nbp = get_nbp_class('complex')(
    #         num_entities=kgidx.num_entities,
    #         num_relations=kgidx.num_relations,
    #         embedding_dim=complex_config[kg]['embedding_dim'],
    #         p=complex_config[kg]['p'],
    #         margin=complex_config[kg]['margin'],
    #         scale=complex_config[kg]['scale'],
    #         device=args.device)
    # if complex_config[kg]['ckpt']:
    #         print("loading model from", complex_config[kg]['ckpt'])
    #         origin_nbp.load_state_dict(torch.load(complex_config[kg]['ckpt']), strict=True)
    # origin_nbp.to(args.device)
    test_dataloader = QueryAnsweringSeqDataLoader_v2(
        formula_path,
        # size_limit=args.batch_size * 1,
        target_lstr=None,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0)
    fof_list = test_dataloader.get_fof_list_no_shuffle()

    # torch.set_default_dtype(torch.float16)
    # relation_matrix_list = torch.load(args.ckpt)
    # n_relation, n_entity = len(relation_matrix_list), relation_matrix_list[0].shape[0]
    # if args.cuda < 0:
    #     cuda_device = torch.device('cpu')
    # else:
    #     cuda_device = torch.device('cuda:{}'.format(args.cuda))
    # test_dataloader = QueryAnsweringSeqDataLoader_v2(
    #     formula_path,
    #     # size_limit=args.batch_size * 1,
    #     target_lstr=args.formula,
    #     batch_size=args.batch_size,
    #     shuffle=False,
    #     num_workers=0)
# e    writer = Writer(case_name=args.ckpt, config=args, log_path='results')
    # fof_list = test_dataloader.get_fof_list_no_shuffle()
    t = tqdm.tqdm(enumerate(fof_list), total=len(fof_list))
    all_metrics =  defaultdict(lambda: defaultdict(list))
    # all_answers, now_formula_index = {}, {}
    # for lstr in test_dataloader.lstr_qaa:
    # all_answers[lstr] = torch.zeros((len(test_dataloader.lstr_qaa[lstr]), n_entity))
    reasoner.cache_adaptive_values(kg, train_kg, ex_nbp, is_cached=False)

    # now_formula_index[lstr] = 0
    for ifof, fof in t:
        # if len(fof.term_grounded_entity_id_dict['s1']) > 1:
        #     continue
        # torch.cuda.empty_cache()
        # consider_list = ['(((((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,e3)))&(r4(e3,e4)))&(r5(s2,e4)))&(r6(e4,f))']
        # if fof.formula not in consider_list:
        #     continue
        reasoner.initialize_with_query(fof)
        query_graph = QueryGraph(fof)
        # continue
        batch_ans_list, metric = [], {}
        num_domain, num_candidate = 2000, 4000

        reasoner.cut_domain(ex_nbp, query_graph, num_domain, num_candidate, train_kg)
        batch_ranked_entity = query_graph.var_domain['f']['ranking2entity']
        batch_entity_rankings = query_graph.var_domain['f']['entity2ranking']

        # reasoner.estimate_variable_embeddings()
        # batch_fvar_emb = reasoner.get_ent_emb('f')
        # batch_entity_rankings, batch_ranked_entity = reasoner.nbp.get_all_entity_rankings(
        #             batch_fvar_emb, score="cos")
        # query_graph.var_assign.update({'f': batch_ranked_entity[:, :num_candidate]})

        # var_assign = {}
        # var_assign.update({'f': batch_ranked_entity[:, :num_candidate]})

                #var_assign = {'f': torch.range(0, 14504, dtype= torch.int64, device=reasoner.nbp.device).repeat(10, 1)}
                # new_var_domain.update({'f':{'entity2ranking':batch_entity_rankings, 'ranking2entity':batch_ranked_entity[:, :num_candidate]}})
        final_ranking = reasoner.solve_EFO1_effcient(ex_nbp, query_graph, num_domain, num_candidate, train_kg, cache = True)

        # try:
        #     final_ranking = reasoner.solve_EFO1_effcient(ex_nbp, query_graph, num_domain, num_candidate, train_kg, cache = False)
        #         #final_ranking = reasoner.back_search(reasoner.nbp, qg, 'f', batch_ranked_entity)
        # except:
        #     print(fof.formula, 'failed')
        #     continue
        batch_re_ranked_entity = batch_ranked_entity.clone()
        batch_re_ranked_entity[:, :num_candidate] = final_ranking
        batch_entity_re_rankings = torch.argsort(batch_re_ranked_entity, dim=-1, descending=False)
        # batch_ans_tensor = torch.stack(batch_ans_list, dim=0)
        # all_answers[fof.lstr][now_formula_index[fof.lstr]: now_formula_index[fof.lstr] + batch_ans_tensor.shape[0], :] \
        # = batch_ans_tensor
        # now_formula_index[fof.lstr] += batch_ans_tensor.shape[0]
        # batch_score = compute_single_evaluation(fof, batch_entity_rankings, kgidx.num_entities, batch_entity_re_rankings)
        compute_evaluation_scores(fof, batch_entity_rankings, all_metrics[fof.lstr], batch_entity_re_rankings)
        sum_metric = defaultdict(dict)
        for lstr in all_metrics:
                for score_name in all_metrics[lstr]:
                    sum_metric[lstr][score_name] = float(
                        np.mean(all_metrics[lstr][score_name]))
        # for metric in batch_score:
        #     if metric not in all_metrics[fof.lstr]:
        #         all_metrics[fof.lstr][metric] = 0
        #     all_metrics[fof.lstr][metric] += batch_score[metric]
        # del batch_score
    for lstr in all_metrics:
        sum_metric[lstr]['num_queries'] = len(all_metrics[lstr]['mrr'])
    print(avg_num(sum_metric))
    print(sum_metric)
    # writer.save_torch(all_answers, 'all_answer_tensor.ckpt')
    # writer.save_pickle(all_metrics, f"all_logging_{args.mode}_0.pickle")
