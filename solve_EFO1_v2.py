import argparse
import json
import logging
import os
import os.path as osp
import random
from collections import defaultdict
from typing import List
import copy
import time

import numpy as np
import scipy.sparse
import torch
import torch.nn.functional as F
import tqdm
import pickle
from torch import nn
from scipy.sparse import csc_matrix, diags, issparse

from src.language.foq import ConjunctiveFormula, DisjunctiveFormula
from src.structure.knowledge_graph import KnowledgeGraph, kg_remove_node
from src.structure.knowledge_graph_index import KGIndex
from src.utils.data import QueryAnsweringSeqDataLoader_v2
from src.utils.class_util import Writer
from src.utils.data_util import RaggedBatch
from train_lmpnn import compute_evaluation_scores

torch.autograd.set_detect_anomaly(True)

parser = argparse.ArgumentParser()
parser.add_argument("--sleep", type=int, default=0)
parser.add_argument("--ckpt", type=str, default='ckpt/FB15k-237/FIT/torch_0.005_0.001.ckpt')
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--cuda", type=int, default=1)
parser.add_argument("--data_folder", type=str, default='data/KG/FB15K-237')
parser.add_argument("--mode", type=str, default='test', choices=['valid', 'test'])
parser.add_argument("--e_norm", type=str, default='Godel', choices=['Godel', 'product'])
parser.add_argument("--c_norm", type=str, default='product', choices=['Godel', 'product'])
parser.add_argument("--max", type=int, default=10)
parser.add_argument("--data_type", type=str, default='EFO1', choices=['BetaE', 'EFO1', 'EFO1_l', 'EFO1_ex'])
parser.add_argument("--formula", type=list, default=['(r1(s1,e1))&((r2(s2,e2))&((r3(e1,e2))&((r4(e1,f))&(r5(e2,f)))))'])#, '(r1(s1,f))&(r2(e1,f))','((r1(s1,e1))&(!(r2(e1,f))))&(r3(s2,f))',  '(r1(s1,e1))&((r2(e1,f))&(!(r3(e1,f))))', '(r1(s1,e1))&((r2(s2,e1))&((r3(e1,f))&(r4(e1,f))))', '(r1(s1,e1))&((r2(e1,e2))&((r3(e1,e2))&(r4(e2,f))))', '(r1(s1,e1))&((r2(e1,e2))&((r3(e2,f))&(r4(e2,f))))', '(r1(s1,f))&(r2(e1,f))',  '(r1(s1,e1))&((r2(s2,e2))&((r3(e1,f))&((r4(e1,f))&((r5(e1,e2))&(r6(e2,f))))))'])
negation_list = ['(r1(s1,f))&(!(r2(s2,f)))', '((r1(s1,f))&(r2(s2,f)))&(!(r3(s3,f)))',
                 '((r1(s1,e1))&(!(r2(s2,e1))))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(s2,f)))',
                 '((r1(s1,e1))&(!(r2(e1,f))))&(r3(s2,f))']
m_list = ['((r1(s1,e1))&(r2(e1,f)))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(e1,f)))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f)))&(r4(e1,e2))', '(((r1(s1,e1))&(r2(e1,e2)))&(r3(e2,f)))&(r4(e2,f))', '(((r1(s1,e1))&(r2(s2,e1)))&(r3(e1,f)))&(r4(e1,f))']

@torch.no_grad()
def solve_conjunctive(positive_graph: KnowledgeGraph, negative_graph: KnowledgeGraph, relation_matrix,
                      now_candidate_set: dict, conjunctive_tnorm, existential_tnorm, now_variable, device,
                      max_enumeration):
    n_entity = relation_matrix[0].shape[0]
    if not positive_graph.triples and not negative_graph.triples:
        return now_candidate_set[now_variable]
    if len(now_candidate_set) == 1:
        return now_candidate_set
    now_leaf_node, adjacency_node, being_asked_variable = \
        find_leaf_node(positive_graph, negative_graph, now_candidate_set, now_variable)
    if now_leaf_node:  # If there exists leaf node in the query graph, always possible to shrink into a sub_problem.
        adjacency_node_list = [adjacency_node]
        if being_asked_variable:
            next_variable = adjacency_node
            sub_pos_g, sub_neg_g = kg_remove_node(positive_graph, now_leaf_node), \
                                   kg_remove_node(negative_graph, now_leaf_node)
            sub_ans = solve_conjunctive(sub_pos_g, sub_neg_g, relation_matrix, now_candidate_set,
                                        conjunctive_tnorm, existential_tnorm, next_variable, device, max_enumeration)
            final_ans = extend_ans(now_leaf_node, adjacency_node, positive_graph, negative_graph, relation_matrix,
                                   now_candidate_set[now_leaf_node], sub_ans, conjunctive_tnorm, existential_tnorm)
            return final_ans
        else:
            answer = cut_node_sub_problem(now_leaf_node, adjacency_node_list, positive_graph, negative_graph,
                                          relation_matrix, now_candidate_set, conjunctive_tnorm, existential_tnorm,
                                          now_variable, device, max_enumeration)
            return answer
    else:
        to_enumerate_node, adjacency_node_list = find_enumerate_node(positive_graph, negative_graph, now_candidate_set,
                                                                     now_variable)
        if max_enumeration:
            easy_candidate = torch.count_nonzero(now_candidate_set[to_enumerate_node] == 1)
            enumeration_num = torch.count_nonzero(now_candidate_set[to_enumerate_node])
            max_enumeration_here = max_enumeration + easy_candidate
            to_enumerate_candidates = torch.argsort(now_candidate_set[to_enumerate_node],
                                                    descending=True)[:min(max_enumeration_here, enumeration_num)]
        else:
            to_enumerate_candidates = now_candidate_set[to_enumerate_node].nonzero()
        this_node_candidates = copy.deepcopy(now_candidate_set[to_enumerate_node])
        all_enumerate_ans = torch.zeros((to_enumerate_candidates.shape[0], n_entity)).to(device)
        if to_enumerate_candidates.shape[0] == 0:
            return torch.zeros(n_entity).to(device)
        for i, enumerate_candidate in enumerate(to_enumerate_candidates):
            single_candidate = torch.zeros_like(now_candidate_set[to_enumerate_node]).to(device)
            candidate_truth_value = this_node_candidates[enumerate_candidate]
            single_candidate[enumerate_candidate] = 1
            now_candidate_set[to_enumerate_node] = single_candidate
            answer = cut_node_sub_problem(to_enumerate_node, adjacency_node_list, positive_graph, negative_graph,
                                          relation_matrix, now_candidate_set, conjunctive_tnorm, existential_tnorm,
                                          now_variable, device, max_enumeration)
            if conjunctive_tnorm == 'product':
                enumerate_ans = candidate_truth_value * answer
            elif conjunctive_tnorm == 'Godel':
                enumerate_ans = torch.minimum(candidate_truth_value, answer)
            else:
                raise NotImplementedError
            all_enumerate_ans[i] = enumerate_ans
        if existential_tnorm == 'Godel':
            final_ans = torch.amax(all_enumerate_ans, dim=-2)
        else:
            raise NotImplementedError
        return final_ans


def find_leaf_node(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate, now_variable):
    """
    Find a leaf node with least possible candidate. The now-asking variable is first.
    """
    return_candidate = [None, None, 0]
    for node in now_candidate:
        adjacency_node_set = set.union(
            *[sub_graph.h2t[node], sub_graph.t2h[node], neg_sub_graph.h2t[node],
              neg_sub_graph.t2h[node]])
        if len(adjacency_node_set) == 1:
            if node == now_variable:
                return node, list(adjacency_node_set)[0], True
            candidate_num = torch.count_nonzero(now_candidate[node])
            if not return_candidate[0] or candidate_num < return_candidate[2]:
                return_candidate = [node, list(adjacency_node_set)[0], candidate_num]
    return return_candidate[0], return_candidate[1], False


def find_enumerate_node(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate, now_variable):
    return_candidate = [None, 100, 100000]
    for node in now_candidate:
        if node == now_variable:
            continue
        adjacency_node_list = list(set.union(*[sub_graph.h2t[node], sub_graph.t2h[node], neg_sub_graph.h2t[node],
                                               neg_sub_graph.t2h[node]]))
        adjacency_node_num = len(adjacency_node_list)
        candidate_num = torch.count_nonzero(now_candidate[node])
        if not return_candidate[0] or adjacency_node_num < len(return_candidate[1]) or \
                (adjacency_node_num == len(return_candidate[1]) and candidate_num < return_candidate[2]):
            return_candidate = node, adjacency_node_list, candidate_num
    return return_candidate[0], return_candidate[1]


@torch.no_grad()
def cut_node_sub_problem(to_cut_node, adjacency_node_list, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph,
                         r_matrix_list, now_candidate_set, conj_tnorm, exist_tnorm, now_variable, device,
                         max_enumeration):
    new_candidate_set = copy.deepcopy(now_candidate_set)
    for adjacency_node in adjacency_node_list:
        adj_candidate_vec = existential_update(to_cut_node, adjacency_node, sub_graph, neg_sub_graph, r_matrix_list,
                                               new_candidate_set[to_cut_node], new_candidate_set[adjacency_node],
                                               conj_tnorm, exist_tnorm)
        new_candidate_set[adjacency_node] = adj_candidate_vec
    new_sub_graph, new_sub_neg_graph = kg_remove_node(sub_graph, to_cut_node), \
                                       kg_remove_node(neg_sub_graph, to_cut_node)
    new_candidate_set.pop(to_cut_node)
    sub_answer = solve_conjunctive(new_sub_graph, new_sub_neg_graph, r_matrix_list, new_candidate_set, conj_tnorm,
                                   exist_tnorm, now_variable, device, max_enumeration)
    return sub_answer


@torch.no_grad()
def existential_update(leaf_node, adjacency_node, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph,
                       r_matrix_list, leaf_candidates, adj_candidates, conj_tnorm, exist_tnorm) -> dict:
    all_prob_matrix = construct_matrix_list(leaf_node, adjacency_node, sub_graph, neg_sub_graph, r_matrix_list,
                                            conj_tnorm)
    if conj_tnorm == 'product':
        all_prob_matrix.mul_(leaf_candidates.unsqueeze(-1))
        all_prob_matrix.mul_(adj_candidates.unsqueeze(-2))
    elif conj_tnorm == 'Godel':
        all_prob_matrix = torch.minimum(all_prob_matrix, leaf_candidates.unsqueeze(-1))
        all_prob_matrix = torch.minimum(all_prob_matrix, adj_candidates.unsqueeze(-2))
    else:
        raise NotImplementedError
    if exist_tnorm == 'Godel':
        prob_vec = torch.amax(all_prob_matrix, dim=-2).squeeze()
    else:
        raise NotImplementedError
    return prob_vec


@torch.no_grad()
def extend_ans(ans_node, sub_ans_node, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, relation_matrix,
               leaf_candidate, sub_ans, conj_tnorm, exist_tnorm):
    all_prob_matrix = construct_matrix_list(sub_ans_node, ans_node, sub_graph, neg_sub_graph, relation_matrix,
                                            conj_tnorm)
    all_prob_matrix.mul_(sub_ans.unsqueeze(-1))
    if exist_tnorm == 'Godel':
        prob_vec = (torch.amax(all_prob_matrix, dim=-2)).squeeze()  # prob*vec is 1*n  matrix
        del all_prob_matrix
    else:
        raise NotImplementedError
    if conj_tnorm == 'product':
        prob_vec = leaf_candidate * prob_vec
    elif conj_tnorm == 'Godel':
        prob_vec = torch.minimum(leaf_candidate, prob_vec)
    else:
        raise NotImplementedError
    return prob_vec


@torch.no_grad()
def construct_matrix_list(head_node, tail_node, sub_graph, neg_sub_graph, relation_matrix_list, conj_tnorm):
    device = torch.device('cuda:{}'.format(args.cuda))
    node_pair, reverse_node_pair = (head_node, tail_node), (tail_node, head_node)
    h2t_relation, t2h_relation = sub_graph.ht2r[node_pair], sub_graph.ht2r[reverse_node_pair]
    h2t_negation, t2h_negation = neg_sub_graph.ht2r[node_pair], neg_sub_graph.ht2r[reverse_node_pair]
    transit_matrix_list = []
    for r in h2t_relation:
        transit_matrix_list.append(relation_matrix_list[r].to(device))
    for r in t2h_relation:
        transit_matrix_list.append(relation_matrix_list[r].transpose(-2, -1).to(device))
    for r in h2t_negation:
        transit_matrix_list.append(1 - relation_matrix_list[r].to_dense().to(device))
    for r in t2h_negation:
        transit_matrix_list.append(1 - relation_matrix_list[r].transpose(-2, -1).to_dense().to(device))
    if conj_tnorm == 'product':
        all_prob_matrix = transit_matrix_list[0]
        for i in range(1, len(transit_matrix_list)):
            if all_prob_matrix.is_sparse and not transit_matrix_list[i].is_sparse:
                all_prob_matrix = all_prob_matrix.to_dense().multiply(transit_matrix_list[i])
            else:
                all_prob_matrix = all_prob_matrix.multiply(transit_matrix_list[i])
    elif conj_tnorm == 'Godel':
        all_prob_matrix = transit_matrix_list[0].to_dense() \
            if transit_matrix_list[0].is_sparse else transit_matrix_list[0]
        for i in range(1, len(transit_matrix_list)):
            all_prob_matrix = torch.minimum(all_prob_matrix, transit_matrix_list[i].to_dense())
    else:
        raise NotImplementedError

    if all_prob_matrix.is_sparse:  # n*n sparse matrix or dense matrix (when only one negation edges)
        return all_prob_matrix.to_dense()
    else:
        return all_prob_matrix


@torch.no_grad()
def solve_EFO1(DNF_formula: DisjunctiveFormula, relation_matrix, conjunctive_tnorm, existential_tnorm, index, device,
               max_enumeration):
    torch.cuda.empty_cache()
    with torch.no_grad():
        sub_ans_list = []
        n_entity = relation_matrix[0].shape[0]
        for sub_formula in DNF_formula.formula_list:
            all_candidates = {}
            for term_name in sub_formula.term_dict:
                if sub_formula.has_term_grounded_entity_id_list(term_name):
                    all_candidates[term_name] = torch.zeros(n_entity).to(device)
                    all_candidates[term_name][sub_formula.term_grounded_entity_id_dict[term_name][index]] = 1
                else:
                    all_candidates[term_name] = torch.ones(n_entity).to(device)
            sub_graph_edge, sub_graph_negation_edge = [], []
            for pred in sub_formula.predicate_dict.values():
                pred_triples = (pred.head.name, sub_formula.pred_grounded_relation_id_dict[pred.name][index],
                                pred.tail.name)
                if pred.negated:
                    sub_graph_negation_edge.append(pred_triples)
                else:
                    sub_graph_edge.append(pred_triples)
            sub_kg_index = KGIndex()
            sub_kg_index.map_entity_name_to_id = {term: 0 for term in sub_formula.term_dict}
            sub_kg = KnowledgeGraph(sub_graph_edge, sub_kg_index)
            neg_kg = KnowledgeGraph(sub_graph_negation_edge, sub_kg_index)
            sub_kg_index.map_relation_name_to_id = {predicate: 0 for predicate in sub_formula.predicate_dict}
            sub_ans = solve_conjunctive(sub_kg, neg_kg, relation_matrix,
                                        all_candidates, conjunctive_tnorm, existential_tnorm, 'f', device,
                                        max_enumeration)
            sub_ans_list.append(sub_ans)
        if len(sub_ans_list) == 1:
            return sub_ans_list[0]
        else:
            if conjunctive_tnorm == 'product':
                not_ans = 1 - sub_ans_list[0]
                for i in range(1, len(sub_ans_list)):
                    not_ans = not_ans * (1 - sub_ans_list[i])
                return 1 - not_ans
            if conjunctive_tnorm == 'Godel':
                final_ans = sub_ans_list[0]
                for i in range(1, len(sub_ans_list)):
                    final_ans = torch.maximum(final_ans, sub_ans_list[i])
                return final_ans
            else:
                raise NotImplementedError


@torch.no_grad()
def compute_single_evaluation(fof, batch_ans_tensor, n_entity):
    k = 'f1'
    metrics = defaultdict(float)
    argsort = torch.argsort(batch_ans_tensor, dim=1, descending=True)
    ranking = argsort.clone().to(torch.float).to(cuda_device)
    ranking = ranking.scatter_(1, argsort, torch.arange(n_entity).to(torch.float).
                               repeat(argsort.shape[0], 1).to(cuda_device))
    for i in range(batch_ans_tensor.shape[0]):
        # ranking = ranking.scatter_(0, argsort, torch.arange(n_entity).to(torch.float))
        # hard_ans = fof.hard_answer_list[i][k]
        # easy_ans = fof.easy_answer_list[i][k]
        hard_ans = fof.hard_answer_list[0][k]
        easy_ans = fof.hard_answer_list[0][k]
        num_hard = len(hard_ans)
        num_easy = len(easy_ans)
        real_ans_num = num_easy + num_hard
        pred_ans_num = torch.sum(batch_ans_tensor[i])
        cur_ranking = ranking[i, list(easy_ans) + list(hard_ans)]
        cur_ranking, indices = torch.sort(cur_ranking)
        masks = indices >= num_easy
        # easy_masks = indices < num_easy
        answer_list = torch.arange(num_hard + num_easy).to(torch.float).to(cuda_device)
        cur_ranking = cur_ranking - answer_list + 1
        # filtered setting: +1 for start at 0, -answer_list for ignore other answers
        # easy_ranking = cur_ranking[easy_masks]
        hard_ranking = cur_ranking[masks]
        # only take indices that belong to the hard answers
        '''
        if easy_ans:
            easy_mrr = torch.mean(1. / easy_ranking).item()
            metrics['easy_queries'] += 1
        else:
            easy_mrr = 0
        metrics['easy_MRR'] += easy_mrr
        '''
        mrr = torch.mean(1. / hard_ranking).item()
        h1 = torch.mean((hard_ranking <= 1).to(torch.float)).item()
        h3 = torch.mean((hard_ranking <= 3).to(torch.float)).item()
        h10 = torch.mean(
            (hard_ranking <= 10).to(torch.float)).item()
        mae = torch.abs(pred_ans_num - real_ans_num).item()
        mape = mae / real_ans_num
        metrics['MAE'] += mae
        metrics['MAPE'] += mape
        metrics['MRR'] += mrr
        metrics['HITS1'] += h1
        metrics['HITS3'] += h3
        metrics['HITS10'] += h10
    metrics['num_queries'] += batch_ans_tensor.shape[0]
    return metrics

@torch.no_grad()
def compute_evaluation_scores_origin(fof, batch_entity_rankings, metric):
    device = 'cpu'
    if 'f' in fof.hard_answer_list[0]:
        k = 'f'
    else:
        k = 'f1'
    for i, ranking in enumerate(torch.split(batch_entity_rankings, 1)):
        ranking = ranking.squeeze()
        if fof.hard_answer_list[i]:
            # [1, num_entities]
            hard_answers = torch.tensor(fof.hard_answer_list[i][k],
                                        device=device).squeeze()
            hard_answer_rank = ranking[hard_answers]

            # remove better easy answers from its rankings
            if fof.easy_answer_list[i][k]:
                easy_answers = torch.tensor(fof.easy_answer_list[i][k],
                                            device=device).squeeze()
                easy_answer_rank = ranking[easy_answers].view(-1, 1)

                num_skipped_answers = torch.sum(
                    hard_answer_rank > easy_answer_rank, dim=0)
                pure_hard_ans_rank = hard_answer_rank - num_skipped_answers

            else:
                pure_hard_ans_rank = hard_answer_rank.squeeze()

        else:
            pure_hard_ans_rank = ranking[
                torch.tensor(fof.easy_answer_list[i][k], device=device)]
        # remove better hard answers from its ranking
        _reference_hard_ans_rank = pure_hard_ans_rank.reshape(-1, 1)
        num_skipped_answers = torch.sum(
            pure_hard_ans_rank > _reference_hard_ans_rank, dim=0
        )
        pure_hard_ans_rank -= num_skipped_answers.reshape(
            pure_hard_ans_rank.shape)

        rr = (1 / (1+pure_hard_ans_rank)).detach().cpu().float().numpy()
        hit1 = (pure_hard_ans_rank < 1).detach().cpu().float().numpy()
        hit3 = (pure_hard_ans_rank < 3).detach().cpu().float().numpy()
        hit10 = (pure_hard_ans_rank < 10).detach().cpu().float().numpy()
        metric['mrr'].append(rr.mean())
        metric['hit1'].append(hit1.mean())
        metric['hit3'].append(hit3.mean())
        metric['hit10'].append(hit10.mean())
    return metric


if __name__ == "__main__":
    args = parser.parse_args()
    print(args)
    torch.set_default_dtype(torch.float16)
    relation_matrix_list = torch.load(args.ckpt)
    n_relation, n_entity = len(relation_matrix_list), relation_matrix_list[0].shape[0]
    if args.cuda < 0:
        cuda_device = torch.device('cpu')
    else:
        cuda_device = torch.device('cuda:{}'.format(args.cuda))
    for i in range(min(400,len(relation_matrix_list))):
        relation_matrix_list[i] = relation_matrix_list[i].to(dtype=torch.float16).to(cuda_device)
    if args.data_type == 'BetaE':
        formula_path = osp.join(args.data_folder, f'betae-{args.mode}-qaa.json')
    elif args.data_type == 'EFO1':
        formula_path = osp.join(args.data_folder, f'real_efo1-{args.mode}-qaa.json')
    elif args.data_type == 'EFO1_l':
        formula_path = osp.join(args.data_folder, f'{args.mode}_1000_real_EFO1_qaa.json')
    elif args.data_type == 'EFO1_ex':
        formula_path = osp.join(args.data_folder, f'{args.mode}_type0013_EFO1ex_qaa.json')
    else:
        raise NotImplementedError
    test_dataloader = QueryAnsweringSeqDataLoader_v2(
        formula_path,
        # size_limit=100,
        # target_lstr= '(r1(s1,e1))&((r2(s2,e2))&((r3(e1,f))&((r4(e1,f))&((r5(e1,e2))&(r6(e2,f))))))',
        target_lstr=args.formula,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0)
    writer = Writer(case_name=args.ckpt, config=args, log_path='results')
    fof_list = test_dataloader.get_fof_list_no_shuffle()
    t = tqdm.tqdm(enumerate(fof_list), total=len(fof_list))
    all_metrics =  defaultdict(lambda: defaultdict(list))
    # all_answers, now_formula_index = {}, {}
    # for lstr in test_dataloader.lstr_qaa:
    # all_answers[lstr] = torch.zeros((len(test_dataloader.lstr_qaa[lstr]), n_entity))
    # now_formula_index[lstr] = 0
    begin_time = time.time()
    for ifof, fof in t:
        torch.cuda.empty_cache()
        batch_ans_list, metric = [], {}
        for query_index in range(len(fof.easy_answer_list)):
            ans = solve_EFO1(fof, relation_matrix_list, args.c_norm, args.e_norm, query_index, cuda_device, args.max)
            batch_ans_list.append(ans)
        batch_ans_tensor = torch.stack(batch_ans_list, dim=0)
        # all_answers[fof.lstr][now_formula_index[fof.lstr]: now_formula_index[fof.lstr] + batch_ans_tensor.shape[0], :] \
        # = batch_ans_tensor
        # now_formula_index[fof.lstr] += batch_ans_tensor.shape[0]
        ranked_entity_ids = torch.argsort(batch_ans_tensor, dim=-1, descending=True)
            # entity_rankings[entity_id] = {rankings} of the entity
        entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
        compute_evaluation_scores_origin(fof, entity_rankings, all_metrics[fof.lstr])
        # batch_score = compute_single_evaluation(fof, batch_ans_tensor, n_entity)
        sum_metric = defaultdict(dict)
        for lstr in all_metrics:
                for score_name in all_metrics[lstr]:
                    sum_metric[lstr][score_name] = float(
                        np.mean(all_metrics[lstr][score_name]))
                    sum_metric[lstr]['num_queries'] = len(all_metrics[lstr]['mrr'])

        # del batch_score, batch_ans_tensor
    end_time = time.time()
    elapsed_time = end_time - begin_time
    print(f"Elapsed time: {elapsed_time} seconds")
    print(all_metrics)
    # writer.save_torch(all_answers, 'all_answer_tensor.ckpt')
    writer.save_pickle(all_metrics, f"all_logging_{args.mode}_0.pickle")
