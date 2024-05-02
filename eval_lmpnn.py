import argparse
import json
import logging
import os
import os.path as osp
import random
from collections import defaultdict

import numpy as np
import networkx as nx
import torch
import tqdm
from src.language.grammar import parse_lstr_to_lformula
from src.language.tnorm import Tnorm
from collections import defaultdict, OrderedDict
from src.pipeline import (LMPNNReasoner, GradientEFOReasoner, LogicalMPLayer,
                          Reasoner)
from src.language.foq import (Atomic, Conjunction, Disjunction,
                              EFO1Query, Negation)
from src.structure import get_nbp_class
from src.structure.knowledge_graph import KnowledgeGraph
from src.structure.knowledge_graph_index import KGIndex
from src.structure.neural_binary_predicate import NeuralBinaryPredicate
from src.utils.data import QueryAnsweringSeqDataLoader

torch.autograd.set_detect_anomaly(True)

from convert_beta_dataset import beta_lstr2name

lstr2name = {parse_lstr_to_lformula(k).lstr: v for k, v in beta_lstr2name.items()}
name2lstr = {v: k for k, v in lstr2name.items()}

negation_query = [name for name in name2lstr if '!' in name]

parser = argparse.ArgumentParser()

# base environment
parser.add_argument("--device", type=str, default="cuda:5")
parser.add_argument("--output_dir", type=str, default='log/FB15k-237/lmpnn-basic')

# input task folder, defines knowledge graph, index, and formulas
parser.add_argument("--task_folder", type=str, default='data/FB15k-237-betae')
parser.add_argument("--train_queries", action='append')
parser.add_argument("--eval_queries", action='append')
parser.add_argument("--batch_size", type=int, default=1024, help="batch size for training")
parser.add_argument("--batch_size_eval_truth_value", type=int, default=32, help="batch size for evaluating the truth value")
parser.add_argument("--batch_size_eval_dataloader", type=int, default=50, help="batch size for evaluation")

# model, defines the neural binary predicate
parser.add_argument("--model_name", type=str, default='complex')
parser.add_argument("--checkpoint_path", type=str, default='pretrain/FB15k-237/FB15k-237-model-rank-1000-epoch-100-1602508358.pt', help="path to the KGE checkpoint")
parser.add_argument("--embedding_dim", type=int, default=1000)
parser.add_argument("--margin", type=float, default=10)
parser.add_argument("--scale", type=float, default=1)
parser.add_argument("--p", type=int, default=1)

# optimization for the entire process
parser.add_argument("--optimizer", type=str, default='AdamW')
parser.add_argument("--epoch", type=int, default=100)
parser.add_argument("--learning_rate", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--noisy_sample_size", type=int, default=128)
parser.add_argument("--temp", type=float, default=0.05)

# reasoning machine
parser.add_argument("--reasoner", type=str, default='lmpnn', choices=['lmpnn', 'gradient', 'beam'])
parser.add_argument("--tnorm", type=str, default='product', choices=['product', 'godel'])

# reasoner = gradient
parser.add_argument("--reasoning_rate", type=float, default=1e-1)
parser.add_argument("--reasoning_steps", type=int, default=1000)
parser.add_argument("--reasoning_optimizer", type=str, default='AdamW')

# reasoner = gnn
parser.add_argument("--num_layers", type=int, default=1)
parser.add_argument("--hidden_dim", type=int, default=4096)
parser.add_argument("--eps", type=float, default=0.1)
parser.add_argument("--depth_shift", type=int, default=0)
parser.add_argument("--agg_func", type=str, default='sum')
parser.add_argument("--checkpoint_path_lmpnn", type=str, default="pretrain/FB15k-237/lmpnn-FB15K-237.ckpt")


class QueryGraph(nx.MultiGraph):
    def __init__(self, input_formula):
        super().__init__()
        index2name, index2edge = OrderedDict(), OrderedDict()
        e_num, f_num = len(input_formula.existential_variable_dict), len(input_formula.free_variable_dict)
        c_num = len(input_formula.term_dict) - e_num - f_num
        for i in range(c_num):
            index2name[i] = 's' + str(i + 1)
        for j in range(e_num):
            index2name[c_num + j] = 'e' + str(j + 1 + c_num)
        for k in range(f_num):
            index2name[c_num + e_num + k] = 'f' + str(k + 1 + c_num + e_num)
        self.add_nodes_from(input_formula.term_dict.keys())

        for pred_name in input_formula.atomic_dict:
            pred = input_formula.atomic_dict[pred_name]
            if pred.negated is False:
                self.add_edge(pred.head.name, pred.tail.name, name=pred_name, type='positive')
            else:
                self.add_edge(pred.head.name, pred.tail.name, name=pred_name, type='negative')
        self.c_num, self.e_num, self.f_num = c_num, e_num, f_num
        self.name2node = {index2name[i]: i for i in index2name}
        self.node_dict = input_formula.term_dict
        self.edge_dict = input_formula.atomic_dict
        self.node_grounded_entity_id_dict = input_formula.term_grounded_entity_id_dict
        self.edge_grounded_entity_id_dict = input_formula.pred_grounded_relation_id_dict
        self.lstr = input_formula.lstr
        shortest_path_dict = {}

        for node in self.node_dict:
            if "e" in node:
                shortest_path_dict[node] = nx.shortest_path(self, node, "f")
        self.ordering_e = sorted(shortest_path_dict, key=lambda x: len(shortest_path_dict[x]))


def compute_evaluation_scores(fof, batch_entity_rankings, metric, batch_entity_re_rankings=None):
    k = 'f'
    for i, ranking in enumerate(torch.split(batch_entity_rankings, 1)):
        ranking = ranking.squeeze()
        if fof.hard_answer_list[i]:
            # [1, num_entities]
            hard_answers = torch.tensor(fof.hard_answer_list[i][k],
                                        device=nbp.device)
            hard_answer_rank = ranking[hard_answers]
            re_hard_answer_rank = batch_entity_re_rankings[i][hard_answers]

            # remove better easy answers from its rankings
            if fof.easy_answer_list[i][k]:
                easy_answers = torch.tensor(fof.easy_answer_list[i][k],
                                            device=nbp.device)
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


def evaluate_by_search_emb_then_rank_truth_value(
        e,
        desc,
        dataloader,
        nbp: NeuralBinaryPredicate,
        reasoner: Reasoner):
    # first level key: lstr
    # second level key: metric name
    metric = defaultdict(lambda: defaultdict(list))
    foqs = dataloader.get_fof_list()

    # conduct reasoning
    with tqdm.tqdm(foqs, desc=desc) as t:
        for query in t:
            reasoner.initialize_with_query(query)
            reasoner.estimate_variable_embeddings()
            with torch.no_grad():
                truth_value_entity_batch = reasoner.evaluate_truth_values(
                    free_var_emb_dict={
                        'f': nbp.entity_embedding.unsqueeze(1)
                    },
                    batch_size_eval=args.batch_size_eval_truth_value)  # [num_entities batch_size]
            ranking_score = torch.transpose(truth_value_entity_batch, 0, 1)
            ranked_entity_ids = torch.argsort(
                ranking_score, dim=-1, descending=True)
            batch_entity_rankings = torch.argsort(
                ranked_entity_ids, dim=-1, descending=False)
            compute_evaluation_scores(
                query, batch_entity_rankings, metric[query.lstr])

            sum_metric = defaultdict(dict)
            for lstr in metric:
                for score_name in metric[lstr]:
                    sum_metric[lstr2name[lstr]][score_name] = float(
                        np.mean(metric[lstr][score_name]))

            postfix = {}
            # postfix['reasoning_steps'] = len(traj)
            postfix['lstr'] = query.lstr
            for name in ['1p', '2p', '3p', '2i', 'inp']:
                if name in sum_metric:
                    postfix[name + '_hit3'] = sum_metric[name]['hit3']
            t.set_postfix(postfix)
            torch.cuda.empty_cache()

    sum_metric['epoch'] = e
    logging.info(f"[{desc}][final] {json.dumps(sum_metric)}")


def evaluate_by_nearest_search(
        e,
        desc,
        dataloader,
        nbp: NeuralBinaryPredicate,
        reasoner: GradientEFOReasoner):
    # first level key: lstr
    # second level key: metric name
    metric = defaultdict(lambda: defaultdict(list))
    fofs = dataloader.get_fof_list()

    # conduct reasoning
    with tqdm.tqdm(fofs, desc=desc) as t:
        for fof in t:
            with torch.no_grad():
                qg = QueryGraph(fof)
                reasoner.initialize_with_query(fof)
                reasoner.estimate_variable_embeddings()
                batch_fvar_emb = reasoner.get_ent_emb('f')
                batch_ranked_entity, batch_entity_rankings = reasoner.nbp.get_all_entity_rankings(
                    batch_fvar_emb, score="cos")
                target = batch_entity_rankings[:, :100]
                num_domain, num_candidate = 1000, 500
                var_domain, var_assign = reasoner.cut_domain(nbp, qg, batch_ranked_entity, num_domain, num_candidate)
                final_ranking = reasoner.assign_and_score(nbp, qg, var_domain, var_assign)
                #final_ranking = reasoner.back_search(nbp, qg, 'f', batch_ranked_entity)
                batch_re_ranked_entity = batch_ranked_entity.clone()
                batch_re_ranked_entity[:, :500] = final_ranking
                batch_entity_re_rankings = torch.argsort(batch_re_ranked_entity, dim=-1, descending=False)
            # [batch_size, num_entities]
            compute_evaluation_scores(
                fof, batch_entity_rankings, metric[fof.lstr], batch_entity_re_rankings)
            t.set_postfix({'lstr': fof.lstr})

            sum_metric = defaultdict(dict)
            for lstr in metric:
                for score_name in metric[lstr]:
                    sum_metric[lstr2name[lstr]][score_name] = float(
                        np.mean(metric[lstr][score_name]))

        postfix = {}
        for name in ['1p', '2p', '3p', '2i', 'inp']:
            if name in sum_metric:
                postfix[name + '_hit3'] = sum_metric[name]['hit3']
        torch.cuda.empty_cache()

    sum_metric['epoch'] = e
    logging.info(f"[{desc}][final] {json.dumps(sum_metric)}")


if __name__ == "__main__":
    # * parse argument
    args = parser.parse_args()

    # * prepare the logger
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(filename=osp.join(args.output_dir, 'output.log'),
                        format='%(asctime)s %(message)s',
                        level=logging.INFO,
                        filemode='wt')

    # * initialize the kgindex
    kgidx = KGIndex.load(
        osp.join(args.task_folder, "kgindex.json"))

    # * load neural binary predicate
    print(f"loading the nbp {args.model_name}")
    nbp = get_nbp_class(args.model_name)(
        num_entities=kgidx.num_entities,
        num_relations=kgidx.num_relations,
        embedding_dim=args.embedding_dim,
        p=args.p,
        margin=args.margin,
        scale=args.scale,
        device=args.device)


    if args.checkpoint_path:
        print("loading model from", args.checkpoint_path)
        nbp.load_state_dict(torch.load(args.checkpoint_path), strict=True)

    nbp.to(args.device)
    print(f"model loaded from {args.checkpoint_path}")

    for param in nbp.parameters():
        param.requires_grad = False

    # * load the dataset, by default, we load the dataset to test
    print("loading dataset")
    if args.eval_queries:
        eval_queries = [name2lstr[tq] for tq in args.eval_queries]
    else:
        #eval_queries = list(name2lstr.values())
        eval_queries = ['(r1(s1,e1))&(r2(e1,f))', '(r1(s1,e1))&((r2(e1,e2))&(r3(e2,f)))'] #'(r1(s1,e1))&(r2(e1,f))'
    print("eval queries", eval_queries)

    valid_dataloader = QueryAnsweringSeqDataLoader(
        osp.join(args.task_folder, 'valid-qaa.json'),
        target_lstr=eval_queries,
        batch_size=args.batch_size_eval_dataloader,
        shuffle=False,
        num_workers=0)

    test_dataloader = QueryAnsweringSeqDataLoader(
        osp.join(args.task_folder, 'test-qaa.json'),
        target_lstr=eval_queries,
        batch_size=args.batch_size_eval_dataloader,
        shuffle=False,
        num_workers=0)

    if args.reasoner in ['gradient', 'beam']:
        # for those reasoners without training
        tnorm = Tnorm.get_tnorm(args.tnorm)

        # todo: add more reasoners
        reasoner = GradientEFOReasoner(
            nbp,
            tnorm,
            reasoning_rate=args.reasoning_rate,
            reasoning_steps=args.reasoning_steps,
            reasoning_optimizer=args.reasoning_optimizer)

        evaluate_by_search_emb_then_rank_truth_value(
            -1, f"valuate validate set", valid_dataloader, nbp, reasoner)
        evaluate_by_search_emb_then_rank_truth_value(
            -1, f"evaluate test set", test_dataloader, nbp, reasoner)

    elif args.reasoner == 'lmpnn':
        # for those reasoners with training
        if args.train_queries:
            train_queries = [name2lstr[tq] for tq in args.train_queries]
        else:
            train_queries = list(name2lstr.values())
        print("train queries", train_queries)

        train_dataloader = QueryAnsweringSeqDataLoader(
            osp.join(args.task_folder, 'train-qaa.json'),
            target_lstr=train_queries,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0)
        lgnn_layer = LogicalMPLayer(hidden_dim=args.hidden_dim,
                                     nbp=nbp,
                                     layers=args.num_layers,
                                     eps=args.eps,
                                     agg_func=args.agg_func)

        if args.checkpoint_path_lmpnn:
            print("loading lmpnn model from", args.checkpoint_path_lmpnn)
            lgnn_layer.load_state_dict(torch.load(args.checkpoint_path_lmpnn), strict=True)

        lgnn_layer.to(nbp.device)

        reasoner = LMPNNReasoner(nbp, lgnn_layer, depth_shift=args.depth_shift)
        print("Is entity embedding optimized ?", lgnn_layer.nbp._entity_embedding.weight.requires_grad)
        print("Is relation embedding optimized ?", lgnn_layer.nbp._relation_embedding.weight.requires_grad)

        optimizer_estimator = getattr(torch.optim, args.optimizer)(
            lgnn_layer.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer_estimator, 50, 0.1)

        ex_nbp = get_nbp_class('ex'+args.model_name)(
            num_entities=kgidx.num_entities,
            num_relations=kgidx.num_relations,
            embedding_dim=args.embedding_dim,
            device=args.device)
        ex_path = "pretrain/FB15k-237/FB15K-237_ExComplEX_Rank1000_RegN3_Lmbda0.05.ckpt"
        ex_nbp.load_state_dict(torch.load(ex_path))
        ex_nbp.to(ex_nbp.device)
        e = 0
        #evaluate_by_nearest_search(e, f"NN evaluate validate set epoch {e}",
        #                                   valid_dataloader, ex_nbp, reasoner)
        evaluate_by_nearest_search(e, f"NN evaluate test set epoch {e}",
                                           test_dataloader, ex_nbp, reasoner)

        print("finish")