"""Experiment 1, GPU part: 200 steps at rho 7, with and without the tree. Rerun to resume.

python exp1.py CACHE OUT [PROTEIN ...]     (CACHE holds <protein>/emb.pt and meta.json)
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bioemu2 import EDMSampler, Protein, System, load_model
from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.denoising.samplers import BatchDrawTreeSampler
from bioemu2.structure.preparation import prepare_sampling_inputs

PROTEINS = "trpcage bba villin_hp35 gb1 ubiquitin calmodulin t4_lysozyme".split()
CHUNK = 100  # structures per network call; lower it if memory runs out
LADDER = ((400.0, 12), (200.0, 25), (100.0, 50), (50.0, 100), (20.0, 200))
RUNS = {  # name: (sampler, batch size, batches)
    "default": (EDMSampler(), 200, 4),
    "tree": (BatchDrawTreeSampler(num_steps=200, rho=7), 200, 4),
    "ladder": (BatchDrawTreeSampler(num_steps=200, rho=7, levels=LADDER), 400, 8),
}


def main():
    cache, out = Path(sys.argv[1]), Path(sys.argv[2])
    model = load_model()

    def denoise(*, coords, sigmas, **kwargs):
        chunks = zip(coords.split(CHUNK), sigmas.split(CHUNK))
        parts = [model.denoise(coords=x, sigmas=s, **kwargs).denoised_coords for x, s in chunks]
        return SimpleNamespace(denoised_coords=torch.cat(parts))

    chunked = SimpleNamespace(
        denoise=denoise,
        edm_schedule=model.edm_schedule,
        compute_static_context=model.compute_static_context,
    )
    for protein in sys.argv[3:] or PROTEINS:
        sequence = json.loads((cache / protein / "meta.json").read_text())["sequence"]
        system = System([Protein(sequence=sequence, asym_ids=["A"])])
        topology, batch = prepare_sampling_inputs(system, device=model.device)
        embeddings = TrunkEmbeddings.load(cache / protein / "emb.pt", model.device)
        alpha = [atom.index for atom in topology.atoms if atom.name == "CA"]
        (out / protein).mkdir(parents=True, exist_ok=True)

        for offset, (name, (sampler, size, batches)) in enumerate(RUNS.items()):
            for index in range(batches):
                path = out / protein / f"{name}{index}.npz"
                if path.exists():
                    continue
                torch.manual_seed(1000 * offset + index)
                start = time.time()
                with torch.no_grad():
                    coords = sampler(
                        batch=batch,
                        score_model=chunked,
                        trunk_embeddings=embeddings,
                        batch_size=size,
                    ).coords[:, : topology.n_atoms]
                xyz = (coords - coords.mean(1, keepdim=True)).cpu().numpy()
                seconds = time.time() - start
                np.savez(path, xyz=xyz, alpha=alpha, seconds=seconds)
                print(f"{path}  {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
