"""Progres family-search sensitivity for CV and SSE embeddings."""
import numpy as np
import torch
import torch.nn.functional as F

def _index(rows):
    return {name: i for i, (name, _) in enumerate(rows)}

@torch.no_grad()
def embed_graphs(model, loader, device):
    model.eval()
    embeddings, rows = [], []
    for data in loader:
        rows.extend(zip(data.name, data.family))
        embeddings.append(model(data.to(device)).cpu())
    return torch.cat(embeddings), rows

def load_embeddings(path):
    dataset = torch.load(path, weights_only=False)
    return dataset["embeddings"], dataset["rows"]

@torch.no_grad()
def family_sensitivity(embeddings, rows, query_names, query_embeddings=None):
    """Same-family hits before the first different-fold hit, including self."""
    z = embeddings.detach().cpu()
    q = z if query_embeddings is None else query_embeddings.detach().cpu()
    families = [family for _, family in rows]
    query_names = set(query_names)
    sensitivities = []
    for i, (name, family) in enumerate(rows):
        if name not in query_names:
            continue
        total_pos = sum(1 if matched_family == family else 0 for matched_family in families)
        distances = (1 - (q[i:i + 1] * z).sum(-1)) / 2
        count_tp = 0
        for j in distances.argsort():
            matched_family = families[j]
            if matched_family == family:
                count_tp += 1
            elif matched_family.rsplit('.', 2)[0] != family.rsplit('.', 2)[0]:
                break
        sensitivities.append(count_tp / total_pos)
    return float(np.mean(sensitivities))


def paired_cosine(embeddings, rows, mod_embeddings, mod_rows):
    """Cosine similarity between each original embedding and its modified circular permutation."""
    idx = _index(rows)
    pairs = [(idx[name], j) for j, (name, _) in enumerate(mod_rows) if name in idx]
    names = [mod_rows[j][0] for _, j in pairs]
    sims = F.cosine_similarity(embeddings[[i for i, _ in pairs]],
                              mod_embeddings[[j for _, j in pairs]], dim=-1)
    return names, sims


def pairs_in_top_n(embeddings, rows, mod_embeddings, mod_rows, n=10):
    """How many modified twins rank in the original embedding top-n neighbours in the database."""
    idx = _index(rows)
    names, sims = paired_cosine(embeddings, rows, mod_embeddings, mod_rows)
    hits = 0
    for name, s in zip(names, sims):
        i = idx[name]
        db = embeddings @ embeddings[i]
        db[i] = -float("inf") # drop the self-hit
        hits += int((db > s).sum().item() < n)
    return hits, len(names)


def substituted_sensitivity(embeddings, rows, mod_embeddings, mod_rows):
    """Family sensitivity on the paired queries, with original then modified query vectors."""
    idx, q = _index(rows), embeddings.clone()
    swapped = []
    for j, (name, _) in enumerate(mod_rows):
        if name in idx:
            q[idx[name]] = mod_embeddings[j]
            swapped.append(name)
    return (family_sensitivity(embeddings, rows, swapped),
            family_sensitivity(embeddings, rows, swapped, query_embeddings=q)) # bear in mind we lose self-match in second call

if __name__ == "__main__":
    dataset = load_embeddings("sorted_results/inference/full_scope95_embed/embeddings.pt")
    circperm = load_embeddings("sorted_results/inference/circperm_embed/embeddings.pt")

    print(len(dataset[0]), len(circperm[0]))
    names, sims = paired_cosine(dataset[0], dataset[1], circperm[0], circperm[1])
    print(f"Stats for {len(sims)} pairs of original and modified embeddings:")
    print(f"Mean: {torch.mean(sims):.4f}, Min: {torch.min(sims):.4f}, Max: {torch.max(sims):.4f}, Std: {torch.std(sims):.4f}")

    hits, total = pairs_in_top_n(dataset[0], dataset[1], circperm[0], circperm[1], n=1)
    print(f"Hits in top 1: {hits}/{total} ({hits/total:.2%})")
    hits, total = pairs_in_top_n(dataset[0], dataset[1], circperm[0], circperm[1], n=5)
    print(f"Hits in top 5: {hits}/{total} ({hits/total:.2%})")
    hits, total = pairs_in_top_n(dataset[0], dataset[1], circperm[0], circperm[1], n=10)
    print(f"Hits in top 10: {hits}/{total} ({hits/total:.2%})")

    res1, res2 = substituted_sensitivity(dataset[0], dataset[1], circperm[0], circperm[1])
    print(f"Family sensitivity on original queries: {res1:.4f}")
    print(f"Family sensitivity on modified queries: {res2:.4f}")

    #print(family_sensitivity(circperm[0], circperm[1], [name for name, _ in circperm[1]]))
