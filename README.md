# NEURAL LOGICAL INDEX FOR FAST KNOWLEDGE GRAPH COMPLEX QUERY ANSWERING

This repository is for implementation for the paper "NEURAL LOGICAL INDEX FOR FAST KNOWLEDGE GRAPH COMPLEX QUERY ANSWERING".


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
(https://github.com/HKUST-KnowComp/FIT), and LARGE SCALE TREE-FORM QUERIES: SMORE  BENCHMARK (https://github.com/google-research/smore). We convert the aforementioned benchmarks, including knowledge graphs and queries, into a uniform format, which can be accessed (https://drive.google.com/drive/folders/19Ps4yMv1QIvzkfihTReWO5VPuMzw8CaU?usp=share_link). Then, after unzipping the query data. an example data folder should look like this:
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

To reproduce the results of basslines in the paper, we have provided the checkpoint for each model foreach knowledge graph, we
offer the checkpoint for six representative model (BetaE, LogicE, ConE, CQD, LMPNN, FIT), which can be downloaded from [here](https://drive.google.com/drive/folders/13S3wpcsZ9t02aOgA11Qd8lvO0JGGENZ2?usp=sharing),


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

The backbone models involves query embedding menthod and knowledge graph embedding with hyper network that address relation tail prediction. offer our used checkpoint can be found here (https://drive.google.com/drive/folders/1xVd-PihAbwi4RE9rmkMGkHtgQLssJZE2?usp=share_link). It should be unzipped and put in the `pretrain` folder. An example of the `pretrain` sub folder  trained on the knowledge graph ``FB15k-237'' should look like this:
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

### 3.1 NLI
We implement NLI using LMPNN and ComplEx as the backbone models. We also present options to cache the scaling values and parallelize the entire search process.

To reproduce our method on the BetaE benchmark, please run the following command:
```angular2html
python solve_EFO1_effcient.py --batch_size 64 --data_folder data/KG/FB15K-237 --cache True --data_type BetaE --num_domain 2000 --num_candidate 2000 
```

To reproduce our method on Real EFO1 benchmark, please run the following command:
```angular2html
python solve_EFO1_effcient.py --batch_size 8 --data_folder data/KG/FB15K-237 --cache True --data_type BetaE --num_domain 2000 --num_candidate 2000 
```

### 3.1 Query embedding method
For query embedding method, including BetaE, LogicE, ConE, please run the following command:

```angular2html
python QG_EFOX.py --config config/LogicE_FB15k-237_EFOX.yaml
```

which is an example for LogicE method on FB15k-237 dataset. The config file in the `config` folder is used to specify 
the model and knowledge graph used in the experiment.

### 3.2 Query graph method: CQD + LMPNN

For LMPNN, note that you need to download the CQD checkpoint as well checkpoint of LMPNN since LMPNN is built upon CQD,
please run the following command for LMPNN on FB15k-237 dataset:

```angular2html
python evaluate_lmpnn.py \
  --task_folder data/FB15k-237-EFOX-final \
  --checkpoint_path ckpt/FB15k-237/CQD/FB15k-237-model-rank-1000-epoch-100-1602508358.pt \
  --checkpoint_path_lmpnn ckpt/FB15k-237/LMPNN/lmpnn-FB15K-237.ckpt \
  --embedding_dim 1000
```


For LMPNN on FB15k:
```angular2html
python evaluate_lmpnn.py \
  --task_folder data/FB15k-EFOX-final \
  --checkpoint_path ckpt/FB15k/CQD/FB15k-model-rank-1000-epoch-100-1602520745.pt \
  --checkpoint_path_lmpnn ckpt/FB15k/LMPNN/lmpnn-FB15K.ckpt \
  --hidden_dim 8192 
```


For LMPNN on NELL:

```angular2html
python3 evaluate_lmpnn.py \
  --task_folder data/NELL-EFOX-final \
  --checkpoint_path ckpt/NELL/CQD/NELL-model-rank-1000-epoch-100-1602499096.pt \
  --checkpoint_path_lmpnn ckpt/NELL/LMPNN/lmpnn-NELL.ckpt \
  --hidden_dim 8192 \
  --temp 0.1 
```

For CQD on FB15k-237:
```angular2html
python evaluate_lmpnn.py \
  --task_folder data/FB15k-237-EFOX-final \
  --reasoner gradient \
  --checkpoint_path ckpt/FB15k-237/CQD/FB15k-237-model-rank-1000-epoch-100-1602508358.pt 
```

For CQD on FB15k:

```angular2html
python evaluate_lmpnn.py \
  --task_folder data/FB15k-EFOX-final \
  --reasoner gradient \
  --checkpoint_path ckpt/FB15k/CQD/FB15k-model-rank-1000-epoch-100-1602520745.pt \
  --hidden_dim 8192 
```

For CQD on NELL:

```angular2html
python3 evaluate_lmpnn.py \
  --task_folder data/NELL-EFOX-final \
  --reasoner gradient \
  --checkpoint_path ckpt/NELL/CQD/NELL-model-rank-1000-epoch-100-1602499096.pt \
  --hidden_dim 8192 
```
### 3.3 Query graph method: FIT

For FIT, please run the following command to run the expriment on FB15k-237: 

```angular2html
python solve_EFOX.py 
```
 
If you want to try to use FIT on KB15k or NELL, please run the following command:

```angular2html
python solve_EFOX.py  --ckpt ckpt/FB15k/FIT/torch_0.005_0.001.ckpt --data_folder data/FB15k-EFOX-final
```

```angular2html
python solve_EFOX.py  --ckpt ckpt/NELL/FIT/torch_0.0002_0.001.ckpt --data_folder data/NELL-EFOX-final
```


We note it may encounter out-of-memory error when running the FIT model on KB15k and NELL as mentioned in the paper, 
which indicates that FIT face the challenge of scalability.



