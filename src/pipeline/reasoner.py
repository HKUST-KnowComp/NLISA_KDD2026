"""
A file maintains various reasoners
"""
from abc import abstractmethod
from collections import defaultdict
import copy
import torch
from torch import nn
import torch.nn.functional as F
from src.language.foq import (Atomic, Conjunction, Disjunction,
                              EFO1Query, Negation)
from src.language.tnorm import ProductTNorm, GodelTNorm

def atomic2str(atomic):
    h = atomic.head.name
    t = atomic.tail.name
    r = atomic.relation
    return f'{r}({h},{t})'

def find_conneced_nodes(var, neighbor_edges, edge2atomic):
    nodes = set()
    for edge in neighbor_edges:
        
        if edge2atomic[edge].head.name == var:
            node = edge2atomic[edge].tail.name
        else:
            node = edge2atomic[edge].head.name 
        if 's' not in node:
            nodes.add(node)
    return nodes

def conj_list(truth_value_list, tnorm):
    assert len(truth_value_list) > 0
    truth_value = truth_value_list[0]
    for i in range(1, len(truth_value_list)):
        truth_value = tnorm.conjunction(truth_value, truth_value_list[i])
    return truth_value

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

    def scaling_rel_prob(self, atomic, is_inv, batch_scores, observed_kg):
        rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
        to_scale = batch_scores.clone()

        for i, r_id in enumerate(rel_id):#TODO:inv
            single_scores = batch_scores[i]
            if is_inv:
                heads = list(observed_kg.r2h[r_id])
                r_scaling =  len(heads) / torch.sum(single_scores[heads]) if len(heads) else 1
            else:
                tails = list(observed_kg.r2h[r_id])
                r_scaling =  len(tails) / torch.sum(single_scores[tails]) if len(tails) else 1
            to_scale[i] = torch.clamp(single_scores * r_scaling, 0, 1)

        return to_scale

    def compute_edge_constraint(self, atomic, var_name, nbp, observed_kg):
                    is_inv =  atomic.tail.name !=  var_name
                    rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                    # rel_emb = nbp.get_ex_relation_emb(rel_id, is_inv)
                    rel_emb = nbp.get_relation_emb(rel_id, is_inv)
                    to_score_emb = nbp.embeddings[0].weight.data

                    ex_rel_emb = F.relu(nbp.score_rt.fc_r(rel_emb)) # Exend!
                    ex_to_score_emb = F.relu(nbp.score_rt.fc_e(to_score_emb))

                    rank = ex_rel_emb.shape[-1] // 2
                    lhs = ex_to_score_emb[:, :rank], ex_to_score_emb[:, rank:]
                    rel = ex_rel_emb[:, :rank], ex_rel_emb[:, rank:]
                    logits = (
                        rel[0] @ lhs[0].transpose(0, 1) +
                        rel[1]  @ lhs[1].transpose(0, 1)
                    )
                    # logits = rel_emb @ to_score_emb.transpose(0,1)
                    if atomic.negated:
                        scaled_prob = None
                    else:
                        scaled_prob = F.sigmoid(logits)
                        # batch_scores = F.softmax(logits, dim=-1)
                        # scaled_prob = self.scaling_rel_prob(atomic, is_inv, batch_scores, observed_kg)
                    return scaled_prob
    def cut_domain(self, nbp, qg, num_domain, num_candidate, observed_kg):

        tnorm = ProductTNorm()

        e_nodes = [node for node in qg.name2node if 'e' in node]
        var_domain =  {var:None for var in e_nodes}

        # use relation constraint to cut domain of variables.
        relation_truth_values = {}
        disj_constraint_score = None
        for sub_edges_f in qg.edges_f:
            conj_constraint_score = None
            for edge_f in sub_edges_f:
                if '!' in edge_f:
                    continue
                atomic = qg.edge2atomic[edge_f]
                constaint_score = self.compute_edge_constraint(atomic, 'f', nbp, observed_kg)
                if conj_constraint_score == None:
                    conj_constraint_score = constaint_score
                else:
                    conj_constraint_score = tnorm.conjunction(conj_constraint_score, constaint_score)
            if disj_constraint_score == None:
                disj_constraint_score = conj_constraint_score
            else:
                disj_constraint_score = tnorm.disjunction(disj_constraint_score, conj_constraint_score)

        ranked_entity_ids = torch.argsort(disj_constraint_score, dim=-1, descending=True)
            # entity_rankings[entity_id] = {rankings} of the entity
        entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
        qg.var_domain['f'] = {'entity2ranking':entity_rankings, 'ranking2entity':ranked_entity_ids}

        for sub_conj_graph in qg.sub_conj_graphs:
            for e_var in sub_conj_graph.ordering_e:
                constaint_e_score = None
                edges_e = [edge for edge in sub_conj_graph.edges if e_var in edge]
                for edge in edges_e:
                    if '!' in edge:
                        continue
                    atomic = qg.edge2atomic[edge]
                    constaint_score = self.compute_edge_constraint(atomic, e_var, nbp, observed_kg)
                    if constaint_e_score == None:
                        constaint_e_score = constaint_score
                    else:
                        constaint_e_score = tnorm.conjunction(constaint_e_score, constaint_score)
                
                ranked_entity_ids = torch.argsort(constaint_e_score, dim=-1, descending=True)
            # entity_rankings[entity_id] = {rankings} of the entity
                entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
                sub_conj_graph.var_domain[e_var] = {'entity2ranking':entity_rankings, 'ranking2entity':ranked_entity_ids[:,:num_domain]}



    def new_cut_domain(self, nbp, qg, num_domain, num_candidate):
        var_domain =  {var:None for var in qg.ordering_e}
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
                    logits = rel_emb @ to_score_emb.transpose(0,1)
                    if atomic.negated:
                        continue
                        batch_scores = F.softmax(logits, dim=-1)
                        scaled_prob = self.scaling_rel_prob(atomic, is_inv, batch_scores, observed_kg)
                        scores_dict[name] = 1 - scaled_prob
                    else:
                        batch_scores = F.sigmoid(logits)
                        scores_dict[name] = batch_scores
                all_scores = torch.stack(list(scores_dict.values()), dim=0)
                final_scores = torch.prod(all_scores, dim=0)
                ranked_entity_ids = torch.argsort(final_scores, dim=-1, descending=True)
            # entity_rankings[entity_id] = {rankings} of the entity
                entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
                values, indices = torch.topk(final_scores, k=num_domain, dim=-1, largest=True)

            for atomic_name in constraint_e_atomics:
                if (e_var, atomic_name) in relation_truth_values:
                    relation_truth_values[(e_var, atomic_name)] = torch.gather(scores_dict[atomic_name], dim=-1, index=indices)
            var_domain[e_var] = ranked_entity_ids[:, :num_domain]
            #new_var_assign[e_var] = {'entity2ranking':entity_rankings, 'ranking2entity':ranked_entity_ids[:, :num_domain]}

        return var_domain

    def cache_adaptive_values(self, kg, observed_kg, ex_nbp, is_cached=True):
        if is_cached:
            self.cache_ada = torch.load(f"/home/wzfei/code/KGRRlib/pretrain/{kg}/cache_ada.pt")
        else:
            self.cache_ada = torch.zeros(ex_nbp.num_entities, ex_nbp.num_relations)
            from tqdm import trange

            for h_index in trange(ex_nbp.num_entities, desc="Processing entities", unit="entity"):

            # for h_index in range(ex_nbp.num_entities):
                with torch.no_grad():
                    # h_emb, r_emb = origin_nbp._entity_embedding.weight[h_index], origin_nbp._relation_embedding.weight

                    h_emb, r_emb = ex_nbp.embeddings[0].weight[h_index], ex_nbp.embeddings[1].weight
                    esitimated_tail_emb = ex_nbp.estimate_tail_emb(h_emb.unsqueeze(0), r_emb)
                    tail_emb = ex_nbp.embeddings[0].weight
                    logits = esitimated_tail_emb @ tail_emb.T
                    init_scaling = torch.logsumexp(logits, -1)
                    for r_index in range(ex_nbp.num_relations):
                        # scores = F.softmax(logits[r_index], dim=-1)
                        observed_t_list = list(observed_kg.hr2t[(h_index, r_index)])
                        # scaling = len(observed_t_list) / torch.sum(scores[observed_t_list]) if len(observed_t_list) else 1
                        # scaling = logits[r_index][observed_t_list].min() if len(observed_t_list) else init_scaling[r_index]
                        scaling = torch.log(torch.exp(logits[r_index][observed_t_list]).min()) if len(observed_t_list) else init_scaling[r_index]
                        self.cache_ada[h_index, r_index] = scaling 
                torch.cuda.empty_cache()
            torch.save(self.cache_ada, f"pretrain/{kg}/cache_ada_exp.pt")
        self.cache_ada = self.cache_ada.to(self.nbp.device)


    def scaling_s_tail_prob(self, atomic, var_domain, var_assign, batch_logits, observed_kg, cache=True):
        if cache:
        # if False:

            h_ids, r_ids = self.formula.term_grounded_entity_id_dict[atomic.head.name], self.formula.pred_grounded_relation_id_dict[atomic.relation]
            scalings = self.cache_ada[h_ids, r_ids]
            # scaled_scores = batch_scores * scalings.unsqueeze(-1)
            scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))
            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            for i, h_index in enumerate(h_ids):
                    r_index = r_ids[i]
                    observed_t_list = observed_kg.hr2t[(h_index, r_index)]
                    if 'f' in  atomic.tail.name:
                        domain_list = var_assign[atomic.tail.name][i].tolist()
                    else:
                        domain_list = var_domain[atomic.tail.name]['ranking2entity'][i].tolist()
                    selected_t_set = set(observed_t_list).intersection(set(domain_list))
                    if len(selected_t_set) > 0:
                        id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                        clamp_scores[i][id_rank] = 1

            return clamp_scores
        
        to_scale = batch_logits.clone() #(N, num_e/f)
        for i in range(batch_logits.shape[0]):
                    h_index, r_index = self.formula.term_grounded_entity_id_dict[atomic.head.name][i], self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                    observed_t_list = observed_kg.hr2t[(h_index, r_index)]
                    if 'e' in atomic.tail.name:
                        domain_list = var_domain[atomic.tail.name]['ranking2entity'][i].tolist()
                    else:
                        domain_list = var_assign[atomic.tail.name][i].tolist()
                    selected_t_set = set(observed_t_list).intersection(set(domain_list))
                    #selected_t_set = set(observed_t_list)
                    num_selected = len(selected_t_set)
                    id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                    # scaling = num_selected / torch.sum(batch_scores[i][id_rank]) if num_selected else 1
                    # scaled_tail_pro = batch_scores[i] * scaling
                    # to_do = torch.exp(torch.topk(batch_logits[i], 3)[0]).mean()
                    # to_do = torch.exp(batch_logits[i][id_rank]).mean() if num_selected else torch.exp(batch_logits).sum()
                    to_do = torch.log(torch.exp(batch_logits[i][id_rank]).min()) if num_selected else torch.logsumexp(batch_logits[i],-1)
                    # to_do = torch.log(torch.exp(batch_logits[i][id_rank]).mean()) if num_selected else torch.log(torch.exp(batch_logits).sum())
                    # to_do = torch.exp(batch_logits[i][id_rank]).mean() if num_selected else torch.exp(batch_logits).sum()
                    # scaled_tail_pro = torch.exp(batch_logits[i]) / to_do
                    scaled_tail_pro = torch.exp((batch_logits[i] - to_do) / 1) 
                    clamp_batch_prob = torch.clamp(scaled_tail_pro, 0, 1)
                    clamp_batch_prob[id_rank] = 1
                    to_scale[i] = clamp_batch_prob

        return to_scale

    def scaling_v_tail_prob(self, atomic, var_domain, var_assign, batch_logits, observed_kg, cache=True):
        if 'e' in atomic.tail.name:
            v_domain_list = var_domain[atomic.tail.name]['ranking2entity'].tolist()
        else:
            v_domain_list = var_assign[atomic.tail.name].tolist()

        if cache:
            h_ids = var_domain[atomic.head.name]['ranking2entity']
            r_ids = torch.as_tensor(self.formula.pred_grounded_relation_id_dict[atomic.relation]).unsqueeze(-1).repeat(1, h_ids.shape[1]).to(h_ids.device)
            scalings = self.cache_ada[h_ids.reshape(-1), r_ids.reshape(-1)].reshape(h_ids.shape)
            # scaled_scores = batch_scores * scalings.unsqueeze(-1)
            scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))
            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            return scalings, clamp_scores
        

        # clamp_scores = torch.zeros(batch_logits.shape[:2]).to(batch_logits.device)
        to_do = torch.logsumexp(batch_logits, -1)
        batch_hs = var_domain[atomic.head.name]['ranking2entity'].tolist()
        for i, hs in enumerate(batch_hs):
            for j, h in enumerate(hs):
                r = self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                observed_t_list = observed_kg.hr2t[(h, r)]
                if len(observed_t_list) == 0:
                    continue
                domain_list = v_domain_list[i]
                selected_t_set = set(observed_t_list).intersection(set(domain_list))
                if len(selected_t_set) == 0:
                    continue
                id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                to_do[i][j] = torch.log(torch.exp(batch_logits[i][j][id_rank]).mean())
        to_scale_score = torch.exp((batch_logits - to_do.unsqueeze(-1)) / 1)
        clamp_batch_prob = torch.clamp(to_scale_score, 0, 1)
        # to_scale_score = batch_logits.clone()
        # for i in range(batch_logits.shape[0]):
        #     for j in range(batch_logits.shape[1]):
        #             h_index, r_index = var_domain[atomic.head.name]['ranking2entity'][i][j].item(), self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
        #             observed_t_list = observed_kg.hr2t[(h_index, r_index)]
        #             domain_list = v_domain_list[i]
        #             selected_t_set = set(observed_t_list).intersection(set(domain_list))
        #             num_selected = len(selected_t_set)
        #             id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
        #             to_do = torch.log(torch.exp(batch_logits[i][j][id_rank]).mean()) if num_selected else torch.logsumexp(batch_logits[i][j],-1)
        #             scaled_tail_pro = torch.exp((batch_logits[i][j] - to_do) / 1)                    
        #             to_scale_score[i][j] = scaled_tail_pro
        # clamp_batch_prob = torch.clamp(to_scale_score, 0, 1)

        return None, clamp_batch_prob


    def scaling_head_prob(self, atomic, var_domain, var_assign, new_var_domain, batch_scores, observed_kg):

        to_scale = batch_scores.clone()
        for i in range(batch_scores.shape[0]):
            for j in range(batch_scores.shape[1]):
                    t_index, r_index = var_assign[atomic.tail.name].data[i,j].item(), self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                    observed_h_list = observed_kg.tr2h[(t_index, r_index)]
                    if 'e' in atomic.head.name:
                        domain_list = var_domain[atomic.head.name][i].tolist()
                    else:
                        domain_list = var_assign[atomic.head.name][i].tolist()
                    selected_h_set = set(observed_h_list).intersection(set(domain_list))
                    num_selected = len(selected_h_set)
                    id_rank = new_var_domain[atomic.head.name]['entity2ranking'][i][list(selected_h_set)]

                    scaling = num_selected / torch.sum(batch_scores[i,:,j][id_rank]) if num_selected else 1
                    scaled_head_pro = batch_scores[i,:,j] * scaling
                    clamp_batch_prob = torch.clamp(scaled_head_pro, 0, 1)
                    to_scale[i,:,j] = clamp_batch_prob

        return to_scale

    def solve_EFO1_effcient(self, nbp, qg, num_domain, num_candidate, observed_kg=None, cache = True):
        # torch.cuda.empty_cache()
        with torch.no_grad():
            tnorm = ProductTNorm()
            batch_disj_truth_values = None
            for i, conj_formula in enumerate(self.formula.formula_list):
                conj_query_graph = qg.sub_conj_graphs[i]
                conj_query_graph.var_domain.update(qg.var_domain)
                var_domain = conj_query_graph.var_domain
                var_assign = {var:None for var in conj_query_graph.ordering_e}
                if len(qg.var_assign) > 0:
                    var_assign.update(qg.var_assign)
                else:
                    var_assign.update({'f': qg.var_domain['f']['ranking2entity'][:, :num_candidate]})
                batch_conj_truth_values = self.assign_and_score(nbp, conj_query_graph, var_domain, var_assign, observed_kg, cache = cache)
                if batch_disj_truth_values == None:
                    batch_disj_truth_values = batch_conj_truth_values
                else:
                    batch_disj_truth_values = tnorm.disjunction(batch_disj_truth_values,batch_conj_truth_values)
            
            sorted_indices = torch.argsort(batch_disj_truth_values, dim=-1, descending=True)
            final_ranking = torch.gather(var_assign['f'], dim=-1, index=sorted_indices)

        return final_ranking

    def assign_and_score(self, nbp, qg, var_domain, var_assign, observed_kg=None, cache = True):
        # var_assign : from the global constraint
        # var_domain : from the local constraint
        # new var_domain : {x: {'entity2ranking':, 'ranking2entity} from the local constraint

        tnorm = ProductTNorm()
        emb_dict, score_dict = defaultdict(list), {}
        constraints_s= {atomic_name for atomic_name in qg.edges if 's' in atomic_name}

        atomic_s2scores = defaultdict(dict)
        for atomic_s in constraints_s:
            # compute constraint related to constant nodes
            atomic = qg.edge2atomic[atomic_s]
            rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
            rel_emb = nbp.get_relation_emb(rel_id)
            if 's' in atomic.head.name:
                    head_id = self.formula.term_grounded_entity_id_dict[atomic.head.name]
                    head_emb = nbp.get_entity_emb(head_id)
                    if 'e' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_domain[atomic.tail.name]['ranking2entity'])
                    else:
                        tail_emb = nbp.get_entity_emb(var_assign[atomic.tail.name])
                    esitimated_tail_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                    logits =  torch.bmm(tail_emb, esitimated_tail_emb.unsqueeze(-1)).squeeze()
                    if len(logits.shape) == 1: # avoild shape=1 when batch size = 1
                        logits = logits.unsqueeze(0)
                    # batch_scores = F.softmax(logits, -1)
                    batch_scores = self.scaling_s_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache= cache)
                    atomic_s2scores[atomic.tail.name].update({atomic_s:batch_scores})

            elif 's' in atomic.tail.name:
                pass
        atomic2truth_values = {}
        for e_var in qg.ordering_e:
            constraints_e = {atomic_name for atomic_name in qg.edges if e_var in atomic_name}
            constraint_e_atomics = {constraint : qg.edge2atomic[constraint] for constraint in constraints_e}
            batch_truth_values = None
            for name, atomic in constraint_e_atomics.items():
                rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                is_inv =  atomic.tail.name != e_var
                rel_emb = nbp.get_relation_emb(rel_id)

                if atomic.tail.name == e_var:
                    tail_emb = nbp.get_entity_emb(var_domain[e_var]['ranking2entity'])
                    if 's' in atomic.head.name:
                        atomic_truth_values =  atomic_s2scores[e_var][name]
                        local_truth_values = atomic_truth_values.unsqueeze(-1)
                    elif 'f' in atomic.head.name:
                        pass
                    else: #'e' in atomic.head.name
                        if var_assign[atomic.head.name] == None:
                            #logits = relation_truth_values[(e_var, name)].unsqueeze(-1)
                            #continue
                            head_emb = nbp.get_entity_emb(var_domain[atomic.head.name]['ranking2entity'])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                            atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache = cache)

                            if len(atomic_s2scores[atomic.head.name]) > 0:
                                s_truth_value_list = list(atomic_s2scores[atomic.head.name].values())
                                s_truth = s_truth_value_list[0]
                                for i in range(1, len(s_truth_value_list)):
                                    s_truth = tnorm.conjunction(s_truth, (s_truth_value_list[i]))
                                local_truth_values ,indices = torch.max(tnorm.conjunction(atomic_truth_values, s_truth.unsqueeze(-1)), dim=-2)
                            else:
                                local_truth_values ,indices = torch.max(atomic_truth_values, dim=-2)

                            local_truth_values = local_truth_values.unsqueeze(-1)
                        else:
                            atomic_truth_values = atomic2truth_values[name]
                            local_truth_values = atomic_truth_values.clone()

                else: #atomic.tail.name != e_var
                    head_emb = nbp.get_entity_emb(var_domain[e_var]['ranking2entity'])
                    if 's' in atomic.tail.name:
                        pass
                    elif 'f' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_assign['f'])
                        rel_emb = rel_emb.unsqueeze(-2)
                        #esitimated_head_emb = nbp.reverse_estimate_head_emb(tail_emb, rel_emb)
                        #logits = torch.bmm(head_emb, esitimated_head_emb.transpose(-1,-2))
                        emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                        atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache=cache)
                        local_truth_values = atomic_truth_values.clone()

                        
                    else: #'e' in atomic.tail.name
                        # We first continue when atomic.tail.name are not 
                        if var_assign[atomic.tail.name] == None:
                            tail_emb = nbp.get_entity_emb(var_domain[atomic.tail.name]['ranking2entity'])
                            #head_emb = nbp.get_entity_emb(var_domain[atomic.head.name])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                            atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache=cache)

                            if len(atomic_s2scores[atomic.tail.name]) > 0:
                                #s_truth_value_list = list(atomic_s2scores[atomic.head.name].values())
                                s_truth_value_list = list(atomic_s2scores[atomic.tail.name].values())
                                s_truth = s_truth_value_list[0]
                                for i in range(1, len(s_truth_value_list)):
                                    s_truth = tnorm.conjunction(s_truth, (s_truth_value_list[i]))
                            local_truth_values ,indices = torch.max(tnorm.conjunction(atomic_truth_values, s_truth.unsqueeze(-2)), dim=-1)
                            local_truth_values = local_truth_values.unsqueeze(-1)

                        else:# the same as 'f' in atomic.tail.name:
                            atomic_truth_values = atomic2truth_values[name]
                            local_truth_values = atomic_truth_values.clone()
                    
                atomic2truth_values[name] = atomic_truth_values

                local_atomic_truth_values = 1 - local_truth_values if atomic.negated else local_truth_values
                score_dict[name] = local_atomic_truth_values

                if batch_truth_values == None:
                    batch_truth_values = local_atomic_truth_values
                else:
                    batch_truth_values = tnorm.conjunction(local_atomic_truth_values, batch_truth_values)

            topk_scores, topk_indices  = torch.topk(batch_truth_values, k=1, dim=-2)
            batch_assigned_entity = torch.gather(var_domain[e_var]['ranking2entity'], dim=1, index = topk_indices.squeeze(-2))
            var_assign[e_var] = batch_assigned_entity
            for name, atomic in constraint_e_atomics.items():
                if 's' in name:
                    atomic2truth_values[name] = torch.gather(atomic2truth_values[name], dim=1, index = topk_indices.squeeze(-2))
                else:
                    if var_assign[atomic.head.name] == None or var_assign[atomic.tail.name] == None:
                        if e_var == atomic.head.name:
                            new_indices = topk_indices.expand(-1, var_domain[atomic.head.name]['ranking2entity'].shape[1], -1)
                            atomic2truth_values[name] = torch.gather(atomic2truth_values[name].transpose(-1,-2), dim=-1, index = new_indices)
                        elif e_var == atomic.tail.name:
                            new_indices = topk_indices.expand(-1, var_domain[atomic.head.name]['ranking2entity'].shape[1], -1)
                            atomic2truth_values[name] = torch.gather(atomic2truth_values[name], dim=-1, index = new_indices)

                        continue # not change
                    atomic2truth_values[name] = torch.gather(atomic2truth_values[name], dim=1, index = topk_indices).squeeze()



        batch_graph_truth_values = None
        for v in atomic_s2scores:
            for atomic_name in atomic_s2scores[v]:
                if atomic_name not in atomic2truth_values:
                    atomic2truth_values[atomic_name] = atomic_s2scores[v][atomic_name]

        for atomic_name, atomic in qg.edge2atomic.items():

            batch_truth_values = atomic2truth_values[atomic_name]

            local_atomic_truth_values = 1 - batch_truth_values if atomic.negated else batch_truth_values
            #batch_atomic_truth_values = 1 - F.sigmoid(batch_scores) if atomic.negated else F.sigmoid(batch_scores)


            if batch_graph_truth_values == None:
                batch_graph_truth_values = local_atomic_truth_values
            else:
                batch_graph_truth_values = tnorm.conjunction(local_atomic_truth_values, batch_graph_truth_values)
        
        # sorted_indices = torch.argsort(batch_graph_truth_values, dim=-1, descending=True)
        # final_ranking = torch.gather(var_assign['f'], dim=-1, index=sorted_indices)

        return batch_graph_truth_values


    def new_assign_and_score(self, nbp, qg, var_domain, var_assign, observed_kg=None, cache = True):
        # var_assign : from the global constraint
        # var_domain : from the local constraint
        # new var_domain : {x: {'entity2ranking':, 'ranking2entity} from the local constraint

        tnorm = ProductTNorm()
        emb_dict, score_dict = defaultdict(list), {}
        constraints_s= {atomic_name for atomic_name in qg.edges if 's' in atomic_name}

        atomic_s2scores = defaultdict(dict)
        for atomic_s in constraints_s:
            # compute constraint related to constant nodes
            atomic = qg.edge2atomic[atomic_s]
            rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
            rel_emb = nbp.get_relation_emb(rel_id)
            if 's' in atomic.head.name:
                    head_id = self.formula.term_grounded_entity_id_dict[atomic.head.name]
                    head_emb = nbp.get_entity_emb(head_id)
                    if 'e' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_domain[atomic.tail.name]['ranking2entity'])
                    else:
                        tail_emb = nbp.get_entity_emb(var_assign[atomic.tail.name])
                    esitimated_tail_emb = nbp.estimate_tail_emb(head_emb, rel_emb)
                    logits =  torch.bmm(tail_emb, esitimated_tail_emb.unsqueeze(-1)).squeeze()
                    if len(logits.shape) == 1: # avoild shape=1 when batch size = 1
                        logits = logits.unsqueeze(0)
                    # batch_scores = F.softmax(logits, -1)
                    batch_scores = self.scaling_s_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache= cache)
                    score_dict[atomic_s] = batch_scores

                    atomic_s2scores[atomic.tail.name].update({atomic_s:batch_scores})

            elif 's' in atomic.tail.name:
                pass
        atomic2truth_values = {}
        todo_edges = copy.deepcopy(qg.edge2atomic)
        node2state = defaultdict(list)
        for e_var in qg.ordering_e[::-1]:
        # for e_var in qg.ordering_e:
            constraints_e = {atomic_name for atomic_name in todo_edges if e_var in atomic_name}
            connect_nodes = find_conneced_nodes(e_var, constraints_e, qg.edge2atomic)
            if len(connect_nodes) > 0:#select  existenial nodes util one node is left, in our case it's f
                leaf_node = 'f'
            else:
                leaf_node = list(connect_nodes)[0]

            constraint_e_atomics = {constraint : qg.edge2atomic[constraint] for constraint in constraints_e}
            batch_truth_values = None
            for name, atomic in constraint_e_atomics.items():
                rel_id = self.formula.pred_grounded_relation_id_dict[atomic.relation]
                is_inv =  atomic.tail.name != e_var
                rel_emb = nbp.get_relation_emb(rel_id)

                if atomic.tail.name == e_var:
                    tail_emb = nbp.get_entity_emb(var_domain[e_var]['ranking2entity'])
                    if 's' in atomic.head.name:
                        atomic_truth_values =  atomic_s2scores[e_var][name]
                        local_truth_values = atomic_truth_values.unsqueeze(-1)
                    elif 'f' in atomic.head.name:
                        pass
                    else: #'e' in atomic.head.name
                        if var_assign[atomic.head.name] == None:
                            #logits = relation_truth_values[(e_var, name)].unsqueeze(-1)
                            #continue
                            head_emb = nbp.get_entity_emb(var_domain[atomic.head.name]['ranking2entity'])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                            atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache = cache)
                            score_dict[name] = atomic_truth_values
                            if len(atomic_s2scores[atomic.head.name]) > 0:
                                s_truth_value_list = list(atomic_s2scores[atomic.head.name].values())
                                s_truth = s_truth_value_list[0]
                                for i in range(1, len(s_truth_value_list)):
                                    s_truth = tnorm.conjunction(s_truth, (s_truth_value_list[i]))
                                local_truth_values ,indices = torch.max(tnorm.conjunction(atomic_truth_values, s_truth.unsqueeze(-1)), dim=-2)
                            else:
                                local_truth_values ,indices = torch.max(atomic_truth_values, dim=-2)
                            # local_truth_values ,indices = torch.max(atomic_truth_values, dim=-2)

                            local_truth_values = local_truth_values.unsqueeze(-1)
                        else:
                            atomic_truth_values = atomic2truth_values[name]
                            local_truth_values = atomic_truth_values.clone()

                else: #atomic.tail.name != e_var
                    head_emb = nbp.get_entity_emb(var_domain[e_var]['ranking2entity'])
                    if 's' in atomic.tail.name:
                        pass
                    elif 'f' in atomic.tail.name:
                        tail_emb = nbp.get_entity_emb(var_assign['f'])
                        rel_emb = rel_emb.unsqueeze(-2)
                        #esitimated_head_emb = nbp.reverse_estimate_head_emb(tail_emb, rel_emb)
                        #logits = torch.bmm(head_emb, esitimated_head_emb.transpose(-1,-2))
                        emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                        logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                        atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache=cache)
                        score_dict[name] = atomic_truth_values
                        local_truth_values = atomic_truth_values.clone()

                        
                    else: #'e' in atomic.tail.name
                        # We first continue when atomic.tail.name are not 
                        if var_assign[atomic.tail.name] == None:
                            tail_emb = nbp.get_entity_emb(var_domain[atomic.tail.name]['ranking2entity'])
                            #head_emb = nbp.get_entity_emb(var_domain[atomic.head.name])
                            rel_emb = rel_emb.unsqueeze(-2)
                            emb_t = nbp.estimate_tail_emb(head_emb, rel_emb)
                            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                            atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(atomic, var_domain, var_assign, logits, observed_kg, cache=cache)
                            score_dict[name] = atomic_truth_values

                            # if len(atomic_s2scores[atomic.head.name]) > 0:
                            #     #s_truth_value_list = list(atomic_s2scores[atomic.head.name].values())
                            #     s_truth_value_list = list(atomic_s2scores[atomic.head.name].values())
                            #     s_truth = s_truth_value_list[0]
                            #     for i in range(1, len(s_truth_value_list)):
                            #         s_truth = tnorm.conjunction(s_truth, (s_truth_value_list[i]))
                            # local_truth_values ,indices = torch.max(tnorm.conjunction(atomic_truth_values, s_truth.unsqueeze(-2)), dim=-1)
                            # local_truth_values = local_truth_values.unsqueeze(-1)

                            local_truth_values = atomic_truth_values
                        else:# the same as 'f' in atomic.tail.name:
                            atomic_truth_values = atomic2truth_values[name]
                            local_truth_values = atomic_truth_values.clone()

                    
                atomic2truth_values[name] = atomic_truth_values

                local_atomic_truth_values = 1 - local_truth_values if atomic.negated else local_truth_values

                if batch_truth_values == None:
                    batch_truth_values = local_atomic_truth_values
                else:
                    batch_truth_values = tnorm.conjunction(local_atomic_truth_values, batch_truth_values)
                if 's' in name or leaf_node in name:
                    del todo_edges[name]
                # del todo_edges[name]

            if atomic.head.name in node2state:
                nodestate = conj_list(node2state[atomic.head.name], tnorm)
                batch_truth_values = tnorm.conjunction(nodestate.unsqueeze(-1), batch_truth_values)          
            state, indices  = torch.max(batch_truth_values, dim=-2)
            node2state[leaf_node].append(state)
            # for node in connect_nodes:
            #     batch_node_value_list = []
            #     for constarint in constraints_e:
            #         if 'f' in constarint:
            #             continue
            #         node_constraint_value = score_dict[constarint]
            #         if 's' in constarint:
            #             node_constraint_value = node_constraint_value.unsqueeze(-1)
            #         batch_node_value_list.append(node_constraint_value)
            #     node_state, _indices = torch.max(conj_list(batch_node_value_list, tnorm), dim=-2)
            #     node2state[node].append(node_state)
            batch_assigned_entity = torch.gather(var_domain[e_var]['ranking2entity'], dim=1, index = indices.squeeze(-2))
            var_assign[e_var] = batch_assigned_entity
            for name, atomic in constraint_e_atomics.items():
                if 's' in name:
                    atomic2truth_values[name] = torch.gather(atomic2truth_values[name], dim=1, index = indices.squeeze(-2))
                else:
                    if var_assign[atomic.head.name] == None or var_assign[atomic.tail.name] == None:
                        if e_var == atomic.head.name:
                            new_indices = indices.expand(-1, var_domain[atomic.head.name]['ranking2entity'].shape[1], -1)
                            atomic2truth_values[name] = torch.gather(atomic2truth_values[name].transpose(-1,-2), dim=-1, index = new_indices)
                        elif e_var == atomic.tail.name:
                            new_indices = indices.unsqueeze(-2).expand(-1, var_domain[atomic.head.name]['ranking2entity'].shape[1], -1)
                            atomic2truth_values[name] = torch.gather(atomic2truth_values[name], dim=-1, index = new_indices)

                        continue # not change


        f_edges =  {atomic_name for atomic_name in todo_edges if 'f' in atomic_name}

        batch_truth_value = conj_list(node2state['f'], tnorm) if 'f' in node2state else None

        for f_edge in f_edges:
            atomic_truth_value = 1 - atomic_s2scores['f'][f_edge] if '!' in f_edge else atomic_s2scores['f'][f_edge]
            if batch_truth_value == None:
                batch_truth_value = atomic_truth_value
            else:
                batch_truth_value = tnorm.conjunction(batch_truth_value, atomic_truth_value)

        return batch_truth_value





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
