"""
A file maintains various reasoners
"""
from abc import abstractmethod
from collections import defaultdict

import torch
from torch import nn
import torch.nn.functional as F
from src.language.foq import (Atomic, Conjunction, Disjunction,
                              EFO1Query, Negation)
from src.language.tnorm import ProductTNorm, GodelTNorm

class Reasoner:
    formula: EFO1Query = None
    term_local_emb_dict = {}

    @abstractmethod
    def initialize_with_query(self, formula:EFO1Query):
        pass

    @abstractmethod
    def estimate_variable_embeddings(self):
        pass

    @abstractmethod
    def initialize_variable_embeddings(self):
        pass


    def cut_domain(self, nbp, qg, var_candidates, num_domain, num_candidate):
        var_domain, var_assign = {var:None for var in qg.ordering_e}, {var:None for var in qg.ordering_e}
        
        var_assign.update({'f': var_candidates[:, :num_candidate]})

        # use relation constraint to cut domain of variables.
        relation_truth_values = {}
        for e_var in ['f'] + qg.ordering_e:
            constraints_e = self.formula.term_name2atomic_name_list[e_var]
            constraint_e_atomics = {constraint:self.formula.atomic_dict[constraint] for constraint in constraints_e}
            scores_dict = {}
            with torch.no_grad():
                for name, atomic in constraint_e_atomics.items():
                    is_inv =  atomic.tail.name !=  e_var
                    rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                    rel_emb = nbp.get_ex_relation_emb(rel_id, is_inv)
                    to_score_emb = nbp.embeddings[0].weight.data

                    scores = rel_emb @ to_score_emb.transpose(0,1)
                    scores_dict[name] = scores
                all_scores = torch.stack(list(scores_dict.values()), dim=0)
                final_scores = torch.prod(F.sigmoid(all_scores), dim=0)
                values, indices = torch.topk(final_scores, k=num_domain, dim=-1, largest=True)

            for atomic_name in constraint_e_atomics:
                relation_truth_values[(e_var, atomic_name)] = torch.gather(scores_dict[atomic_name], dim=-1, index=indices)
            var_domain[e_var] = indices

        return var_domain, var_assign

    def assign_and_score(self, nbp, qg, var_domain, var_assign):
        tnorm = ProductTNorm()
        emb_dict, score_dict = defaultdict(list), {}
        for e_var in qg.ordering_e:
            constraints_e = self.formula.term_name2atomic_name_list[e_var]
            constraint_e_atomics = {constraint:self.formula.atomic_dict[constraint] for constraint in constraints_e}
            batch_truth_values = None
            for name, atomic in constraint_e_atomics.items():
                rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                is_inv =  atomic.tail.name != e_var
                rel_emb = nbp.get_relation_emb(rel_id)

                if atomic.tail.name == e_var:
                    tail_emb = nbp.get_entity_emb(var_domain[e_var])
                    if 's' in atomic.head.name:
                        head_id = self.formula.term_grounded_entity_id_dict[atomic.head.name]
                        head_emb = nbp.get_entity_emb(head_id)
                        esitimated_tail_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits =  torch.bmm(tail_emb, esitimated_tail_emb.unsqueeze(-1))
                    elif 'f' in atomic.head.name:
                        pass
                    else: #'e' in atomic.head.name
                        if var_assign[atomic.tail.name] == None:
                            #logits = relation_truth_values[(e_var, name)].unsqueeze(-1)
                            continue
                            #head_emb = nbp.get_entity_emb(var_domain[atomic.tail.name])
                            #rel_emb = rel_emb.unsqueeze(-2)
                            #emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            #logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                        else:
                            pass

                else: #atomic.tail.name != e_var
                    head_emb = nbp.get_entity_emb(var_domain[e_var])
                    if 's' in atomic.tail.name:
                        pass
                    elif 'f' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_assign['f'])
                        rel_emb = rel_emb.unsqueeze(-2)
                        #esitimated_head_emb = nbp.reverse_estimate_head_emb(tail_emb, rel_emb)
                        #logits = torch.bmm(head_emb, esitimated_head_emb.transpose(-1,-2))
                        emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                    else: #'e' in atomic.tail.name
                        # We first continue when atomic.tail.name are not 
                        if var_assign[atomic.tail.name] == None:
                            pass
                        else:# the same as 'f' in atomic.tail.name:
                            tail_emb = nbp.get_entity_emb(var_assign['f'])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                batch_atomic_truth_values = 1 - F.sigmoid(logits) if atomic.negated else F.sigmoid(logits)
                score_dict[name] = batch_atomic_truth_values
                #emb_dict[atomic.head.name].append(head_emb)
                #emb_dict[atomic.tail.name].append(tail_emb)
                #emb_dict[atomic.relation].append(rel_emb)
                if batch_truth_values == None:
                    batch_truth_values = batch_atomic_truth_values
                else:
                    batch_truth_values = tnorm.conjunction(batch_atomic_truth_values, batch_truth_values)

            topk_scores, topk_indices  = torch.topk(batch_truth_values, k=1, dim=-2)
            batch_assigned_entity = torch.gather(var_domain[e_var], dim=1, index = topk_indices.squeeze())
            var_assign[e_var] = batch_assigned_entity

            
        score_i_dict, truth_i_list = {}, []
        term2emb = {}
        for term in qg._node:
                if "s" in term:
                    head_id = self.formula.term_grounded_entity_id_dict[term]
                    term2emb[term] = nbp.get_entity_emb(head_id)
                else:
                    var_ids = var_assign[term]
                    term2emb[term] = nbp.get_entity_emb(var_ids)

        batch_graph_truth_values = None
        for atomic_name, atomic in self.formula.atomic_dict.items():
            head_emb, tail_emb = term2emb[atomic.head.name], term2emb[atomic.tail.name]
            rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
            rel_emb = nbp.get_relation_emb(rel_id)
            if "s" in atomic.head.name and 's' not in atomic.tail.name:
                esitimated_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                batch_scores = torch.bmm(tail_emb, esitimated_emb.unsqueeze(-1)).squeeze()
            elif "s" not in atomic.head.name and 's' in atomic.tail.name:
                pass

            elif "s" not in atomic.head.name and 's' not in atomic.tail.name:
                rel_emb = rel_emb.unsqueeze(-2)
                esitimated_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                batch_scores= nbp.entity_pair_scoring(tail_emb, esitimated_emb)
            elif "s"  in atomic.head.name and 's' not in atomic.tail.name:
                pass#Actually useless

            batch_atomic_truth_values = 1 - F.sigmoid(batch_scores) if atomic.negated else F.sigmoid(batch_scores)

            if batch_graph_truth_values == None:
                batch_graph_truth_values = batch_atomic_truth_values
            else:
                batch_graph_truth_values = tnorm.conjunction(batch_atomic_truth_values, batch_graph_truth_values)
        
        sorted_indices = torch.argsort(batch_graph_truth_values, dim=-1, descending=True)
        final_ranking = torch.gather(var_assign['f'], dim=-1, index=sorted_indices)

        return final_ranking

    def back_search(self, nbp, qg, var_name, var_candidates):
        tnorm = ProductTNorm()
        var_domain, var_assign = {var:None for var in qg.ordering_e}, {var:None for var in qg.ordering_e}
        
        k_ = 500
        domain_len = 1000

        var_assign.update({'f': var_candidates[:, :k_]})

        # use relation constraint to cut domain of variables.
        relation_truth_values = {}
        for e_var in ['f'] + qg.ordering_e:
            constraints_e = self.formula.term_name2atomic_name_list[e_var]
            constraint_e_atomics = {constraint:self.formula.atomic_dict[constraint] for constraint in constraints_e}
            scores_dict = {}
            with torch.no_grad():
                for name, atomic in constraint_e_atomics.items():
                    is_inv =  atomic.tail.name !=  e_var
                    rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                    rel_emb = nbp.get_ex_relation_emb(rel_id, is_inv)
                    to_score_emb = nbp.embeddings[0].weight.data

                    scores = rel_emb @ to_score_emb.transpose(0,1)
                    scores_dict[name] = scores
                all_scores = torch.stack(list(scores_dict.values()), dim=0)
                final_scores = torch.prod(F.sigmoid(all_scores), dim=0)
                values, indices = torch.topk(final_scores, k=domain_len, dim=-1, largest=True)

            for atomic_name in constraint_e_atomics:
                relation_truth_values[(e_var, atomic_name)] = torch.gather(scores_dict[atomic_name], dim=-1, index=indices)
            var_domain[e_var] = indices

        emb_dict, score_dict = defaultdict(list), {}
        for e_var in qg.ordering_e:
            constraints_e = self.formula.term_name2atomic_name_list[e_var]
            constraint_e_atomics = {constraint:self.formula.atomic_dict[constraint] for constraint in constraints_e}
            batch_truth_values = None
            for name, atomic in constraint_e_atomics.items():
                rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                is_inv =  atomic.tail.name != e_var
                rel_emb = nbp.get_relation_emb(rel_id)

                if atomic.tail.name == e_var:
                    tail_emb = nbp.get_entity_emb(var_domain[e_var])
                    if 's' in atomic.head.name:
                        head_id = self.formula.term_grounded_entity_id_dict[atomic.head.name]
                        head_emb = nbp.get_entity_emb(head_id)
                        esitimated_tail_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits =  torch.bmm(tail_emb, esitimated_tail_emb.unsqueeze(-1))
                    elif 'f' in atomic.head.name:
                        pass
                    else: #'e' in atomic.head.name
                        if var_assign[atomic.tail.name] == None:
                            #logits = relation_truth_values[(e_var, name)].unsqueeze(-1)
                            continue
                            #head_emb = nbp.get_entity_emb(var_domain[atomic.tail.name])
                            #rel_emb = rel_emb.unsqueeze(-2)
                            #emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            #logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                        else:
                            pass

                else: #atomic.tail.name != e_var
                    head_emb = nbp.get_entity_emb(var_domain[e_var])
                    if 's' in atomic.tail.name:
                        pass
                    elif 'f' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_assign['f'])
                        rel_emb = rel_emb.unsqueeze(-2)
                        #esitimated_head_emb = nbp.reverse_estimate_head_emb(tail_emb, rel_emb)
                        #logits = torch.bmm(head_emb, esitimated_head_emb.transpose(-1,-2))
                        emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                    else: #'e' in atomic.tail.name
                        # We first continue when atomic.tail.name are not 
                        if var_assign[atomic.tail.name] == None:
                            pass
                        else:# the same as 'f' in atomic.tail.name:
                            tail_emb = nbp.get_entity_emb(var_assign['f'])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                batch_atomic_truth_values = 1 - F.sigmoid(logits) if atomic.negated else F.sigmoid(logits)
                score_dict[name] = batch_atomic_truth_values
                #emb_dict[atomic.head.name].append(head_emb)
                #emb_dict[atomic.tail.name].append(tail_emb)
                #emb_dict[atomic.relation].append(rel_emb)
                if batch_truth_values == None:
                    batch_truth_values = batch_atomic_truth_values
                else:
                    batch_truth_values = tnorm.conjunction(batch_atomic_truth_values, batch_truth_values)

            topk_scores, topk_indices  = torch.topk(batch_truth_values, k=1, dim=-2)
            batch_assigned_entity = torch.gather(var_domain[e_var], dim=1, index = topk_indices.squeeze())
            var_assign[e_var] = batch_assigned_entity
            
        score_i_dict, truth_i_list = {}, []
        term2emb = {}
        for term in qg._node:
                if "s" in term:
                    head_id = self.formula.term_grounded_entity_id_dict[term]
                    term2emb[term] = nbp.get_entity_emb(head_id)
                else:
                    var_ids = var_assign[term]
                    term2emb[term] = nbp.get_entity_emb(var_ids)

        batch_graph_truth_values = None
        for atomic_name, atomic in self.formula.atomic_dict.items():
            head_emb, tail_emb = term2emb[atomic.head.name], term2emb[atomic.tail.name]
            rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
            rel_emb = nbp.get_relation_emb(rel_id)
            if "s" in atomic.head.name and 's' not in atomic.tail.name:
                esitimated_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                batch_scores = torch.bmm(tail_emb, esitimated_emb.unsqueeze(-1)).squeeze()
            elif "s" not in atomic.head.name and 's' in atomic.tail.name:
                pass

            elif "s" not in atomic.head.name and 's' not in atomic.tail.name:
                rel_emb = rel_emb.unsqueeze(-2)
                esitimated_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                batch_scores= nbp.entity_pair_scoring(tail_emb, esitimated_emb)
            elif "s"  in atomic.head.name and 's' not in atomic.tail.name:
                pass#Actually useless

            batch_atomic_truth_values = 1 - F.sigmoid(batch_scores) if atomic.negated else F.sigmoid(batch_scores)

            if batch_graph_truth_values == None:
                batch_graph_truth_values = batch_atomic_truth_values
            else:
                batch_graph_truth_values = tnorm.conjunction(batch_atomic_truth_values, batch_graph_truth_values)
        
        sorted_indices = torch.argsort(batch_graph_truth_values, dim=-1, descending=True)
        final_ranking = torch.gather(var_assign['f'], dim=-1, index=sorted_indices)

        return final_ranking

    def set_local_embedding(self, key, tensor):
        self.term_local_emb_dict[key] = tensor

    def term_initialized(self, term_name):
        return self.formula.has_term_grounded_entity_id_list(term_name) \
                    or self.term_local_emb_dict[term_name] is not None

    def get_ent_emb(self,
                    term_name,
                    begin_index=None,
                    end_index=None):
        if self.formula.has_term_grounded_entity_id_list(term_name):
            emb = self.nbp.get_entity_emb(
                self.formula.get_term_grounded_entity_id_list(term_name))
        elif self.term_local_emb_dict[term_name] is not None:
            emb = self.term_local_emb_dict[term_name]
        else:
            raise KeyError("Embedding does not found")
        # when it is not free variable, we consider the batch
        if begin_index is not None and end_index is not None:
            emb = emb[begin_index: end_index]
        return emb

    def get_rel_emb(self,
                    rel_name,
                    begin_index=None,
                    end_index=None,
                    inv=False):
        emb = self.nbp.get_relation_emb(
            self.formula.get_pred_grounded_relation_id_list(rel_name), inv)
        if begin_index is not None and end_index is not None:
            emb = emb[begin_index: end_index]
        return emb



    def evaluate_truth_values(self, free_var_emb_dict={}, batch_size_eval=None):
        """
        Input args:

        Return args:
        """
        def run_in_batch(batch_size):
            begin_idx = 0
            end_idx = begin_idx + batch_size
            collect = []
            while begin_idx < self.formula.num_instances:
                ret = self.batch_evaluate_truth_values(
                    free_var_emb_dict,
                    self.formula.formula,
                    begin_idx, end_idx)
                collect.append(ret)

                begin_idx = end_idx
                end_idx = begin_idx + batch_size
                end_idx = min(self.formula.num_instances, end_idx)

            return torch.cat(collect, dim=-1)

        if batch_size_eval:
            return run_in_batch(batch_size=batch_size_eval)
        else:
            return run_in_batch(batch_size=self.formula.num_instances)

    def batch_evaluate_truth_values(self,
                                    var_emb_assignment,
                                    formula,
                                    begin_index,
                                    end_index):
        """
        Recursive evaluation of the formula functions
        Input args:
            formula: the formula at this time
        Return args:
            - truth values in shape either:
                 [num candidate answers, batch size]
                 or
                 [batch size]
        """

        if isinstance(formula, Conjunction):
            return self.tnorm.conjunction(
                self.batch_evaluate_truth_values(
                    var_emb_assignment,
                    formula.formulas[0],
                    begin_index,
                    end_index),
                self.batch_evaluate_truth_values(
                    var_emb_assignment,
                    formula.formulas[1],
                    begin_index,
                    end_index))

        elif isinstance(formula, Disjunction):
            return self.tnorm.disjunction(
                self.batch_evaluate_truth_values(
                    var_emb_assignment,
                    formula.formulas[0],
                    begin_index,
                    end_index),
                self.batch_evaluate_truth_values(
                    var_emb_assignment,
                    formula.formulas[1],
                    begin_index,
                    end_index))

        elif isinstance(formula, Negation):
            return self.tnorm.negation(
                self.batch_evaluate_truth_values(
                    var_emb_assignment,
                    formula.formula,
                    begin_index,
                    end_index))

        elif isinstance(formula, Atomic):
            head_name = formula.head.name
            if head_name in var_emb_assignment:
                head_emb = var_emb_assignment[head_name]
            else:
                head_emb = self.get_ent_emb(head_name, begin_index, end_index)

            tail_name = formula.tail.name
            if tail_name in var_emb_assignment:
                tail_emb = var_emb_assignment[tail_name]
            else:
                tail_emb = self.get_ent_emb(tail_name, begin_index, end_index)

            pred_name = formula.relation
            rel_emb = self.get_rel_emb(pred_name, begin_index, end_index)

            batch_score = self.nbp.embedding_score(head_emb, rel_emb, tail_emb)
            batch_truth_value = self.nbp.score2truth_value(batch_score)
#             batch_truth_value = batch_score  # CQD's trick for 2i, 3i
            return batch_truth_value
