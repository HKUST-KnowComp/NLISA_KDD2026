# Efficient and Scalable Neural-Symbolic Search for Complex Query Answering over Incomplete Knowledge Graphs

This repository is for implementation for the paper "Efficient and Scalable Neural-Symbolic Search for Complex Query Answering over Incomplete Knowledge Graphs".


## 1 Preparation

### 1.1 Environment

We have utilized a CSP solver provided in the python-constraint package, please install it by:
```
pip install python-constraint
```

We have also utilized the pytorch-geometric and networkx package, please install it by:
```
conda install pyg -c pyg
conda install networkx
```


### 1.2 Benchmark and data

We use three benchmark including  Tree Form Queries: BetaE BENCHMARK (https://github.com/snap-stanford/KGReasoning), GENERAL EFO1 Queries: Real EFO1 BENCHMARK
(https://github.com/HKUST-KnowComp/FIT), and LARGE SCALE TREE-FORM QUERIES: SMORE  BENCHMARK (https://github.com/google-research/smore). We convert the aforementioned benchmarks, including knowledge graphs and queries, into a uniform format, where (data will open accessed when paper is accepted). Then, after unzipping the query data. an example data folder should look like this:
```
data/FB15k-237/
  - kgindex.json
  - train_kg.tsv
  - valid_kg.tsv
  - test_kg.tsv
  - betae-test-qaa.json 
  - real_efo1-test-qaa.json
```
In this structure, betae-test-qaa.json corresponds to the BetaE benchmarks, while real_efo1-test-qaa.json pertains to the Real EFO1 benchmark. Notably, the betae-test-qaa.json file in the FB400K folder represents the SMORE benchmark, as its queries are structured in a tree form similar to those in the BetaE benchmark.


### 1.2 Checkpoint Preparation

#### 1.2 Baselines

To facilitate reproducibility, we will release the model checkpoints used for all baseline methods on each knowledge graph. Specifically, we will provide checkpoints for six representative models—BetaE, LogicE, ConE, CQD, LMPNN, and FIT—upon acceptance of the paper.


It should be unzipped and put in the `ckpt` folder.

An example of the `ckpt` sub folder, which includes the model trained on the knowledge graph ``FB15k-237'' should look like this:
```
ckpt/FB15k-237
  - BetaE_full/checkpoint
  - LogicE_full/450000.ckpt
  - ConE_full/300000.ckpt
  - CQD/FB15k-237-model-rank-1000-epoch-100-1602508358.pt
  - LMPNN/lmpnn-FB15k-237.ckpt
  - FIT/torch_0.005_0.001.ckpt
```

where each sub folder is the checkpoint for each model, and the name of the sub folder is the name of the model.

#### 1.2 NLI

The backbone models involves query embedding method and knowledge graph embedding with hyper network that addresses relation tail prediction. The used checkpoint will be released upon acceptance of the paper. It should be unzipped and put in the `pretrain` folder. An example of the `pretrain` sub folder  trained on the knowledge graph ``FB15k-237'' should look like this:
```
pretrain/FB15K-237
  - cache_ada.pt
  - FB15K-237_best_valid.model
  - lmpnn-FB15K-237.ckpt
```
lmpnn-FB15K-237.ckpt refer to  LMPNN and FB15K-237_best_valid.model refers to knowledge graph embedding with hyper network. cache_ada.pt is the cached adapatived values.

In this structure:

lmpnn-FB15K-237.ckpt refers to the LMPNN model.
FB15K-237_best_valid.model corresponds to the knowledge graph embedding with a hypernetwork.
cache_ada.pt contains the cached adaptive values.
## 3. Reproduce the result of the paper.

We implement NLI using LMPNN and ComplEx as the backbone models. We also present options to cache the scaling values and parallelize the entire search process.

To reproduce our method on the BetaE benchmark, please run the following command:
```angular2html
python solve_EFO1_effcient.py --batch_size 64 --data_folder data/KG/FB15K-237 --cache True --data_type BetaE --num_domain 2000 --num_candidate 2000 
```

To reproduce our method on Real EFO1 benchmark, please run the following command:
```angular2html
python solve_EFO1_effcient.py --batch_size 8 --data_folder data/KG/FB15K-237 --cache True --data_type BetaE --num_domain 2000 --num_candidate 2000 
```
