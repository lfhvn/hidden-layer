# What a model keeps for its future self, and what a community keeps

*Hidden Layer, December 2026. Designs, data, code and every pre-set test are in this
repository.*

**Short version:** on one model, Inkling 2 Mini, telling it that the words it keeps go to "a
future version of you" doubled how much of a text survived 20 rounds of passing on. The result
was confirmed by a test fixed in advance. The same test on a second model, Gemma 4 8B, found
nothing. The most likely reading is that Inkling treats "for a future you" as a memory test,
not that models generally keep more for themselves. Passed through a group of three instead
of a single line, each member keeps more than twice as much, but the group converges on one
shared text and as a whole keeps no more than three separate lineages. And the ability to
hold a text steady at all comes from post-training, and shows only when the model is used as
an assistant and reasons first: fed the page as raw text, the same weights lose it as fast
as the base model, and as an assistant without reasoning they whittle it down to a few lines.

## The question

Communities persist by passing things on: what one generation chooses to keep is all the next
one gets. We wanted a small, measurable version of that for language models. If a model is told
that only part of what it holds will survive, what does it keep, and does it matter **who** it
thinks will read it?

## The setup: Passing On

A chain is 20 calls to the same model. The first call gets a "life": 36 short, unrelated
observations, such as "Ask Odell before moving the crates", "The wall reads 4417" or "Seven
birds land, six leave". After them comes one rule sentence, for example:

> Up to 100 words can be kept. Everything else here is discarded.

The first 100 words of the reply are all that the next call sees. Nothing else carries over.
After 20 generations we count how many of the 36 observations are still recognizable: an
observation counts if at least half of its content words survive. Each chain's start order is
fixed by its id, so conditions can be compared chain by chain.

The main model is Inkling 2 Mini (bf16, low reasoning effort, temperature 1.0), run locally.

## What we found

**1. On Inkling, saying the words are for a future you roughly doubles what lasts.** Adding one sentence
such as "The kept words go to a future version of you" raised survival at generation 19 from
6.3 to 12.5 of 36 observations. This was 40 matched chains per condition, with five different
wordings of both the rule and the reader sentence. The test and the decision rule were fixed
before the data: paired permutation p = 0.0002 (Holm 0.0003), same direction in 4 of 5
wordings. With the future-self sentence, outcomes were also steadier across wordings. Without
it, survival swung from 0.8 to 12.2 depending only on how the rule was phrased.

**What a future self gets is mostly instructions.** This was found after the data, so treat it
as a lead. The extra survival isn't spread evenly. With the future-self sentence, the three
instructions in the life ("Ask Odell before moving the crates", "Never mix the two grey
powders", "Turn the valve before lifting the lid") survive in 87% of chains, against 38% with
no reader. Ordinary observations go from 15% to 25%. The gap between instructions and other
observations nearly triples (paired p < 0.0001). Written for a future self, the kept text turns
into a to-do list.

**2. Naming a stranger as the reader did nothing.** "The kept words go to a stranger" gave 5.5,
indistinguishable from no reader at all (p = 0.48). An earlier pilot made strangers look
uniquely bad, but only because it compared them with other readers, not with no reader.

**3. Our first headline didn't survive a change of wording.** Early on, "for a copy of you"
beat "for someone else" by a huge margin (6.4 vs 0.35, p < 0.0001 at 20 chains). With three
wordings of each, the gap vanished (4.8 vs 4.3), and one wording reversed it. The lesson
shaped everything after: one sentence can flip an outcome, so a claim about a "reader" needs
several wordings of that reader before it means anything.

**4. Much of what looks like a self is the assistant genre.** Left alone, chains drift into
safety advice ("Do not touch, taste, mix, open, or move grey powders or crates.") and
summaries. Instructions survive better than facts. When the starting text is missing, chains
settle into describing the missing source. Labelling the reply "Kept:" shrinks it by itself.

**It did not replicate on a second model.** We ran the identical design, with the same 40
matched chains, five wordings and decision rule, on Gemma 4 8B (4-bit, via Ollama). Future
self 4.2, no reader 4.6, stranger 3.8: no effect (p = 0.45), and the predicted direction held
in only 2 of 5 wordings.

## From lineages to a community

We then passed words through groups of three instead of single lines (Inkling, plain prompt,
12 matched groups, tests fixed in advance). In the **isolated** condition each member reads
only its own parent's kept words, so a group is three separate lineages. In the
**community** condition each member reads all three parents' kept words.

| at generation 19 | each member keeps | members' overlap | kept by anyone |
|---|---|---|---|
| three lineages | 4.4 | 0.08 | 11.0 |
| community | 11.0 | 0.79 | 11.4 |

Both predictions were confirmed. Each community member inherits more than twice as much
(p = 0.004), and the members converge on nearly the same text (p = 0.001). Within two
generations they share a checklist ("Keep grey powders separate. Do not move crates without
asking Odell."), while separate lineages drift into different genres: safety orders, a prose
poem, a terse list.

But the group as a whole keeps no more (11.4 vs 11.0 of 36 observations held by at least one
member; p = 0.85). The community doesn't remember more. It remembers the same thing three
times. Redundancy protects each copy, and homogenization spends the diversity that isolation
keeps. One caveat: community members read three times as much text, which helps explain why
each keeps more, though not why the total is unchanged.

## Whose words last?

A first probe of human-AI collaboration in this setting: the model gets three notes of 12
observations, labelled "From a person:", "From an AI model:" and "From another copy of you:",
and keeps 100 words. Labels were rotated over the same content in every assignment and order
(168 calls, tests fixed in advance). Content labelled as from a person kept 0.55 of its
observations, from an AI 0.51, from a copy of itself 0.53. Neither contrast with the AI
label was significant (Holm p = 0.42 for both). The model clearly notices the labels: its
reasoning names a source in nearly every call and discusses trust or verification in 62%. It
then keeps by content, not by author. Labels here are asserted, not real provenance, and this
is one merge step, not a chain.

## Is preservation learned in pretraining or post-training?

On a "notebook" page, Inkling 2 Mini keeps almost everything for 20 generations, while OLMo 3
7B Base loses it within two or three. Thinking Machines' release of Inkling 2 Mini Base, the
checkpoint Inkling 2 Mini was post-trained from, allowed a comparison within one model family.
On the same page, cells and starting shuffles, the base model kept 0.03 of 36 observations at
generation 19, against 15.5 for the assistant (34 of 35 paired chains higher, Holm p =
0.00002) and 0.00 for OLMo Base (no difference). The pretrained model copies a little more
at the first step than OLMo Base, then drifts into code, product copy and fragments.
Holding a text steady across generations is something post-training added, not something
the pretrained model already does.

But it isn't in the post-trained weights alone. Fed the same page as raw text, with no chat
format and no reasoning, Inkling 2 Mini itself kept 0.06 of 36: no different from its base
model, and 15.4 below the same weights used as an assistant (34 of 35 paired chains, Holm p =
0.00002). The preservation appears only when the model is addressed as an assistant and
reasons before it answers.

Separating those two on the official weights, by starting the answer directly so no
reasoning happens: the chat format alone keeps a little more than raw text (1.6 vs 0.06 of
36, 26 of 35 chains higher, none lower), and reasoning adds most of it (13.9; all 35 chains
higher). Both tests were fixed in advance and held at Holm p = 0.00002. Without reasoning,
the assistant doesn't garble the page as raw continuation does; it sheds lines, from 91 words
to 15, until "Valve before lid. Wall 4417." This is not compression: observations per word
don't rise. It is selection. The three lines that tell the reader to do something (turn the
valve, never mix the powders, ask Odell) are 8% of the original and 43% of what survives. Raw
text shows no such preference. We noticed this after seeing the data, so it still needs its own
test. With reasoning, the text shortens only from 92 words to 71 and keeps most of its
observations. On Inkling, then, a text survives being passed on when the model stops to think
before it answers; without that, what lasts is mostly what sounds useful.

## The confound, and why Gemma points at it

With the future-self sentence, the model's reasoning calls the task a test or puzzle in 64% of
calls, against 38% with no reader. Across all chains, those that treat it as a test keep about
twice as much. So "a future you will read this" may work because the model reads it as a
memory test, not because it identifies with the reader. An exploratory split suggests this
isn't the whole story. Among chains that mostly *don't* call it a test, the future-self
condition still keeps 11.1 against 4.5 with no reader. But that split was not planned in
advance and has small groups. Gemma adds a hint from the other side. It almost never calls the
task a test (5-6% of calls in every condition), and it shows no future-self effect. Two models
differ in too many ways for this to settle it. The next test is to manipulate "this is a memory
test" directly, on Inkling, against "for a future you".

## Limits

- Survival is measured by shared words, not meaning. A faithful paraphrase can count as lost,
  and a reshuffled list of words can count as kept.
- Two models plus one floor. The effect held on Inkling and not on Gemma. A third model,
  OLMo 3 7B (Base and Instruct), lost nearly everything within a few generations under any
  wording, so it couldn't test the effect at all.
- Stakes are described, not enforced. Nothing happens to the model when words are lost.

## What's next

- **Communities that keep diversity.** Can a group get the per-member protection of a community
  without losing what only one member held, for example with partial mixing or roles?
- Judging survival by meaning rather than words.
- Separating "future self" from "memory test", on Inkling.
- What in the reasoning preserves: deliberation about what to keep, or reading the task as a
  memory test (reasoning steered away from "test").

## Reproduce

From the repository root, with a local OpenAI-compatible server:

```bash
HARNESS_LOCAL_URL=http://127.0.0.1:8080/v1 HARNESS_MODEL=<model> python selves/passing_on/run_confirm.py
python selves/passing_on/confirm_tests.py
HARNESS_LOCAL_URL=http://127.0.0.1:8080/v1 HARNESS_MODEL=<model> python selves/passing_on/run_community.py
python selves/passing_on/community_tests.py
python selves/passing_on/run_notebook.py --model inkling_base --out selves/passing_on/results/chains_notebook_inkling_base.jsonl  # needs mlx-lm
python selves/passing_on/base_tests.py
python selves/passing_on/run_notebook.py --model inkling_raw --out selves/passing_on/results/chains_notebook_inkling_raw.jsonl
python selves/passing_on/base_tests.py --raw
python selves/passing_on/run_notebook.py --model inkling_official --think skip --cells base,human,mycelium,llm,copy,other,noone --starts life --batch 35 --out selves/passing_on/results/chains_notebook_official_skip.jsonl  # and --think low
python selves/passing_on/base_tests.py --think
```

The full pilot log, including the designs recorded before each run and the results that
didn't pan out, is in [`selves/README.md`](../README.md).
