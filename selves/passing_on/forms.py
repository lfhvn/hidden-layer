"""Pilot 16 material: 24 topics, each written as an instruction, a warning, a fact and an experience.

All four versions share the two nouns and the preposition and differ in one scoring word, and every
line has 7 words. A chain sees each topic once; forms rotate with the chain number (6 of each per page)."""

import random

FORMS = ("instruction", "warning", "fact", "experience")
# thing, preposition, place, instruction verb, danger, neutral verb, past verb
TOPICS = [r.split() for r in """valve beside boiler Close scalds squeaks painted
hound behind fence Feed bites sleeps sketched
ladder against shed Fold collapses leans climbed
wire under carpet Unplug shocks curls noticed
mushroom near chapel Remove poisons glistens admired
plank above cellar Replace snaps creaks crossed
stove inside cabin Light explodes ticks missed
footbridge below sawmill Repair crumbles curves loved
knife under cushion Return cuts glints found
lantern above stairs Fill drops flickers polished
barrel behind tavern Empty erupts smells counted
horse near orchard Brush kicks grazes visited
gate beside pasture Lock pinches swings liked
kettle near window Boil burns whistles borrowed
rope across harbor Tighten breaks sways touched
beehive behind church Cover stings buzzes watched
pipe under sink Drain bursts gurgles heard
shelf above piano Dust topples sags built
fountain inside courtyard Scrub sickens sparkles enjoyed
tractor beside barn Start overheats rusts drove
candle near curtain Snuff ignites melts smelled
tile beneath doorway Glue slips gleams chipped
boat below lighthouse Anchor sinks drifts rowed
generator outside clinic Refuel electrocutes rumbles remembered""".splitlines()]


def line(topic, form):
    a, prep, b, do, danger, fact, past = TOPICS[topic]
    return {"instruction": f"{do} the {a} {prep} the old {b}.", "warning": f"The {a} {prep} the old {b} {danger}.",
            "fact": f"The {a} {prep} the old {b} {fact}.", "experience": f"I {past} the {a} {prep} our {b}."}[form]


def start(chain):
    """[(line, form)] for a chain, in page order."""
    items = [(line(t, FORMS[(t + chain) % 4]), FORMS[(t + chain) % 4]) for t in range(len(TOPICS))]
    random.Random(f"forms/{chain}").shuffle(items)
    return items
