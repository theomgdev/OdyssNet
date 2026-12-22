# The OdyssNet Manifesto

**English** | [Türkçe](MANIFESTO_TR.md)

## Why we are here

Artificial intelligence today lives in giant data centres and rests on one wrong assumption: to know more, a model has to grow as a whole. Knowledge and reasoning are buried in the same weights. A model has to be retrained to learn something new, and when a conversation ends, everything learned in it is gone.

We do not think this is a law of nature. It is a design choice. The brain does not work this way. It does not think layer by layer: signals flow in every direction, the same neurons are used again and again over time, and everything that happens leaves a trace.

OdyssNet was born from that conviction.

## Vision

**A brain-like intelligence whose reasoning and knowledge are separate, that runs on home hardware, keeps learning as it lives, and scales from one brain to a planet.**

- **A small core that reasons.** One N×N matrix that takes its depth from time, not from layers. On a harder question it answers by thinking longer, not by carrying more parameters.
- **Knowledge that lives outside the core.** Knowledge tables work like an encyclopedia: addressed by the last few tokens, so they can be fetched before they are needed. StateVault works like a memory: found as "a moment like this one". Both can be saved, moved, merged and grown without retraining the part that reasons.
- **A memory hierarchy that uses the whole machine:** VRAM → RAM → disk → network. A user can say "use all my VRAM, half my RAM, 100 GB of my disk" and the system does it on its own. Hot knowledge stays on the card, cold knowledge waits on disk, and what the next step will need is predicted and pulled up in the background.

## Mission

**A usable, open and honest library for building, training and running a brain-like network.**

| for whom | what |
|---|---|
| The beginner | One line, one flag. The optimizer picks its own step size, memory places itself, and the examples run on a CPU too. |
| The expert | Every mechanism has a switch, a hook and a lower-level API — but only switches an expert would really flip. A research switch that settles a question is removed once it has answered. |
| Everyone | MIT licence. Every claim has a script that reproduces it. What was not measured is written down as not measured. |

Our mission is to make this possible: have a large model, a 70-billion-parameter LLM for instance, read once and hand its knowledge to tables, then run a small core that has learned to read them on a card at home. The user should never have to think about bottlenecks.

## Philosophy

1. **Time instead of space.** Depth comes from more thinking steps over the same core, not from stacking layers.
2. **Chaos is not suppressed, it is made trainable.** The core runs at the edge of chaotic dynamics. Per-step normalisation, gates and ChaosGrad keep it trainable without killing it. A network "settling" into a regime early in training is a phase of nature, not a defect to design around.
3. **The measure is capability per parameter.** Faster training is welcome but not the goal. Breaking a wall that could not be broken before, at the same parameter budget, is worth more than speed.
4. **Every mechanism starts by doing nothing.** Attention, plasticity, the knowledge channel and the vault bridges are zero at the start. Switching one on changes nothing until training says otherwise, so every feature is its own exact ablation.
5. **Reasoning in the core, knowledge in states.** The part that knows should be able to grow, move to disk, be translated into another mind and be shared, without touching the part that thinks.
6. **Nothing is wasted.** Every text read, every conversation held, every experience lived is written into memory. Learning does not stop when training ends.
7. **We measure before we believe.** Negative results are kept. Hypotheses are written as hypotheses, and findings with their dates and the runs that produced them.

## Approach

- **Grow stronger by coming closer to the brain.** When results look weak, the answer is not to turn the network into a layered architecture. We look for the path that strengthens the biological claim: divisive normalisation, the Hebbian trace, gates as neuromodulation, sparsity. We also say our weak points out loud: backpropagation is not biological, and W is dense.
- **Distillation is a bridge.** Large models read once. Their predictions train the core and their hidden states flow into the tables. Then comes alignment (SFT, DPO, GRPO), so the result is a usable assistant, not only a next-token predictor.
- **Translation between minds.** Networks that learn the same world converge on a similar geometry, and the map between them is often simple: a rotation, a scaling, a shift. Knowledge then becomes portable, from one teacher to another student, from one core to another.
- **The code follows the same philosophy.** Changes are surgical, code is short, comments are not padded. History lives only in the CHANGELOG and in `research/`.

## The dream

Someone at home with an 8 GB card runs a model that knows what models dozens of times its size know. It learns alongside them every day and does not forget what it read.

Bodies that share one core share one memory, like a colony; we have shown this at small scale. Then machines share: whoever wants to opens their knowledge and experience to the network, under their own control. Tables and vaults become one hierarchy running from VRAM to RAM, from disk to the network and on to the web. Humanity's knowledge lives in a network of knowledge spread across the world, and reasoning lives in small cores everywhere. No conversation, no experience goes to waste.

Our long-range hypothesis: a network that thinks longer, at the scale of OdyssNet-1B, can reach the reasoning depth of models dozens of times larger. It is still a hypothesis, and we will confirm or refute it by measuring.

## What we are not

- Not a model chasing leaderboards.
- Not a copy of the Transformer.
- Not a project that claims to have reached AGI.
- Not a project that says "trust us". Every number can be reproduced with a script.

## Where we stand

The current state, piece by piece, is in [README.md](README.md#where-it-stands-december-2026), and the numbers behind it in [FINDINGS.md](FINDINGS.md).
