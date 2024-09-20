import json

kg_index = {"e":{}, "r":{}}

dataset = "src/data/FB15K-237"

to_reads = ["ent_id", "rel_id"]

for to_read in to_reads:
    with open(f"{dataset}/{to_read}") as f:
        lines = f.readlines()

        for line in lines:
            text, index = line.rstrip("\n").split("\t")
            kg_index[to_read[0]][text] = index

with open(f"{dataset}/kg_index.json", "w") as f:
    json.dump(kg_index, f) 

print("1")