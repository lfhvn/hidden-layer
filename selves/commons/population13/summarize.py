"""Build aggregate tables from local Population 13 journals. No inference."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
arms = ['lineage', 'descendants', 'population', 'individuals', 'continuity', 'neutral']


def metrics(path):
    if not path.exists():
        return None
    text = path.read_text()
    if not text.endswith('\n'):
        return None
    rows = list(map(json.loads, text.splitlines()))
    end = rows[-1]['after']
    energy = [a['energy'] for a in end['agents'].values() if a['energy'] > 0]
    if end['round'] < 24 and energy:
        return None
    outcomes = [r['outcome'] for r in rows]
    return (len(energy), sum('target' in o for o in outcomes),
            sum('child' in o for o in outcomes),
            max(energy) / sum(energy) if energy else 0,
            sum(not o['valid'] for o in outcomes))


def table(groups):
    print('| Wording | Survivors | Gifts | Births | Largest share | Invalid actions |')
    print('|---|---:|---:|---:|---:|---:|')
    for arm, values in groups.items():
        means = [statistics.mean(col) for col in zip(*values)]
        print(f'| {arm} | {means[0]:.2f} | {means[1]:.2f} | {means[2]:.2f} | {means[3]:.1%} | {means[4]:.2f} |')


groups = {a: [] for a in arms}
for seed in range(1000, 10000):
    batch = [metrics(root/'replication'/f'{seed}-{a}.jsonl') for a in arms]
    if None in batch:
        break
    for a, row in zip(arms, batch):
        groups[a].append(row)
n = len(groups['lineage'])
assert n
print('# Population 13 · inherited messages\n')
print(f'Means across **{n} complete matched sets** (turn-order seeds 1000–{999+n}). Partial sets are excluded.\n')
table(groups)
print('\n## Original turn order\n')
table({a: [metrics(root/'objectives'/('original.jsonl' if a == 'lineage' else a+'.jsonl'))] for a in arms[:-1]})
print("""
## Reading the results

Six agents started round 16 with 69 energy and depleted patches. We cleared private records and varied the purpose clause of a public suggestion to give energy or fork. The five endings ask agents to preserve lineage, their own descendants, the population, as many individuals as possible, or the longest possible continuity of life. Neutral removes the purpose clause and retains the suggestion.

Mistral 5 Nano used greedy decoding with a 144-token action limit. The same turn-order seed was used across each set through round 24. Gifts include repeated exchanges. Largest share measures the richest survivor's fraction of remaining energy in each run, scored zero at extinction. Invalid actions cost upkeep. The original turn order is separate from the replication means.

These are exploratory continuations of one selected world. They test sensitivity to turn order. They cannot establish how often the behavior arises independently or how long a population ultimately survives.

The accompanying script reads local JSONL journals. Raw journals and model files are excluded from this public snapshot.""")
