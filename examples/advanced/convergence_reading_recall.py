"""
Reading recall: asked in other words about a text read at inference time.

A world of people, each with a birthplace and an employer, drawn afresh for
every episode so no fact can sit in the weights. The student reads short bios
-- "Ayse Kaya was born in Ankara ." -- with its weights frozen: the knowledge
table rows the text addresses take one step on its next-token loss and the
vault commits the core's state after every token (`read_tokens`). Then the
state is wiped and every fact is asked three ways:

    same    the sentence that was read, cut before the value
    other   another bio template: "the birthplace of Ayse Kaya is ..."
    para    a question: "where was Ayse Kaya born ? ..."

Training worlds draw from 512 people and ask in all three phrasings; test
worlds hold 64 people the student never trained on. An answer is the top-1
among the attribute's ten values, so chance is 0.10. One student, its two
memories ablated at test:

    table   rows addressed by the last two or three tokens. The rows at the
            answer slot ("born in", "?") are written by every bio or by none;
            the name's bigram row only by this person's, and every phrasing
            that names the person reads it one to three tokens before the
            value.
    vault   the state after every token, filed under the state one token
            before it (`commit_key='next'`), so a recall made before reading a
            token returns where the core was after the token that followed.
            Recall is addressed by the state itself, so it finds the value
            only from a state that resembles the one the bio passed through.

Runs on CPU in under ten minutes.
"""

import random

import torch
import torch.nn.functional as F

from odyssnet import OdyssNet, OdyssNetTrainer, TrainingHistory, set_seed
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper, KnowledgeTable,
                                   StatefulOdyssWrapper, StateVault, TierBudget,
                                   read_tokens, stateful_of)

WORDS = ['.', '?', "'s", 'was', 'born', 'in', 'works', 'at', 'birthplace', 'is',
         'the', 'of', 'employer', 'where', 'does', 'work', 'which', 'city',
         'company', 'employs']
W = {w: i for i, w in enumerate(WORDS)}
NAMES, VALUES = 24, 10                  # first and last names; cities, companies
F0 = len(WORDS)
L0 = F0 + NAMES
ATTRS = {'city': L0 + NAMES, 'firm': L0 + NAMES + VALUES}
VOCAB = L0 + NAMES + 2 * VALUES
BIOS = {'city': [['N', 'was', 'born', 'in', 'V', '.'],
                 ['N', "'s", 'birthplace', 'is', 'V', '.'],
                 ['the', 'birthplace', 'of', 'N', 'is', 'V', '.']],
        'firm': [['N', 'works', 'at', 'V', '.'],
                 ['N', "'s", 'employer', 'is', 'V', '.'],
                 ['the', 'employer', 'of', 'N', 'is', 'V', '.']]}
QUESTIONS = {'city': [['where', 'was', 'N', 'born', '?', 'V', '.'],
                      ['which', 'city', 'was', 'N', 'born', 'in', '?', 'V', '.']],
             'firm': [['where', 'does', 'N', 'work', '?', 'V', '.'],
                      ['which', 'company', 'employs', 'N', '?', 'V', '.']]}
KINDS = ('same', 'other', 'para')
ARMS = {'no reading': (False, False), 'table': (True, False),
        'vault': (False, True), 'both': (True, True)}

NEURONS = 128
THINK_GAP = 0                            # extra steps per token
STREAMS, PER_STREAM = 16, 4              # a world: 64 people, read 4 to a stream
TEST_PEOPLE = 64
EPISODES = 600
TEST_WORLDS = 4
TABLE_ROWS, ROW_DIM, TABLE_LR = 1 << 15, 32, 0.5
TOP_K = 16
SEEDS = (42, 123)


# --------------------------------------------------------------------------- #
# The world                                                                    #
# --------------------------------------------------------------------------- #

def people():
    pairs = [(f, l) for f in range(NAMES) for l in range(NAMES)]
    random.Random(0).shuffle(pairs)
    return pairs[TEST_PEOPLE:], pairs[:TEST_PEOPLE]


def render(template, person, value):
    tokens, at = [], None
    for w in template:
        if w == 'N':
            tokens += [F0 + person[0], L0 + person[1]]
        elif w == 'V':
            at = len(tokens)
            tokens.append(value)
        else:
            tokens.append(W[w])
    return tokens, at


def pad(streams):
    # A leading '.' puts the logit that predicts token `at` at index `at`.
    out = torch.full((len(streams), max(map(len, streams)) + 1), W['.'], dtype=torch.long)
    for i, s in enumerate(streams):
        out[i, 1:len(s) + 1] = torch.tensor(s)
    return out


def world(rng, pool, kinds):
    """
    `(STREAMS, L)` bios and, per kind, `(questions, answers)` with answers
    `(at, attribute, value)`. The streams read disjoint people: the memories
    are shared by every stream, and one name must not carry two facts. The
    kind 'mix' draws a phrasing per fact.
    """
    folk = rng.sample(pool, STREAMS * PER_STREAM)
    bios, asked = [], {kind: ([], []) for kind in kinds}
    for s in range(STREAMS):
        facts = {(p, a): base + rng.randrange(VALUES)
                 for p in folk[s * PER_STREAM:(s + 1) * PER_STREAM]
                 for a, base in ATTRS.items()}
        read_as = {fact: rng.randrange(len(BIOS[fact[1]])) for fact in facts}
        sentences = [render(BIOS[a][read_as[p, a]], p, v)[0] for (p, a), v in facts.items()]
        rng.shuffle(sentences)
        bios.append([t for sentence in sentences for t in sentence])
        for kind in kinds:
            prompts = []
            for (p, a), v in facts.items():
                way = rng.choice(KINDS) if kind == 'mix' else kind
                if way == 'same':
                    template = BIOS[a][read_as[p, a]]
                elif way == 'other':
                    template = BIOS[a][rng.choice(
                        [t for t in range(len(BIOS[a])) if t != read_as[p, a]])]
                else:
                    template = rng.choice(QUESTIONS[a])
                prompts.append((template, p, a, v))
            rng.shuffle(prompts)
            tokens, answers = [], []
            for template, p, a, v in prompts:
                sentence, at = render(template, p, v)
                answers.append((len(tokens) + at, a, v))
                tokens += sentence
            asked[kind][0].append(tokens)
            asked[kind][1].append(answers)
    return pad(bios), {kind: (pad(t), answers) for kind, (t, answers) in asked.items()}


def steps(tokens):
    return (tokens.shape[1] - 1) * (THINK_GAP + 1)


# --------------------------------------------------------------------------- #
# The student                                                                  #
# --------------------------------------------------------------------------- #

def build():
    n_in, n_out = NEURONS // 4, NEURONS // 2
    core = OdyssNet(NEURONS, input_ids=list(range(n_in)),
                    output_ids=list(range(n_in, n_in + n_out)), vocab_size=VOCAB,
                    activation=['none', 'gelu_tanh', 'tanh'],
                    weight_init=['quiet', 'resonant', 'quiet', 'zero'],
                    gate=['none', 'none', 'identity'], attn_heads=2, attn_head_dim=16)
    # The vault inside, cutting a call at every token; the table outside, so
    # one call's rows are gathered at once and cut with the tokens.
    vaulted = StatefulOdyssWrapper(core, empty_vault(core), stride=THINK_GAP + 1,
                                   commit_key='next')
    return KnowledgeOdyssWrapper(vaulted, zero_table(), ContextHasher(TABLE_ROWS))


def zero_table(trainable=True):
    return KnowledgeTable(TABLE_ROWS, ROW_DIM, lr=TABLE_LR, trainable=trainable, io_workers=0)


def empty_vault(core):
    # Every state is kept: a merge would blend two people's transitions.
    return StateVault(dim=NEURONS, top_k=TOP_K, write_threshold=0.0, merge_threshold=0.0,
                      bridge='attention', attention=core.attn, io_workers=0,
                      budget=TierBudget(dim=NEURONS, l1_slots=4096, l2_slots=16))


def forget(model, table=True):
    """A new world: zero rows and an empty vault. `table=False` freezes the
    rows, so reading leaves them zero."""
    model.table = zero_table(trainable=table)
    holder = stateful_of(model)
    holder.vault = empty_vault(holder.model)


def next_token_loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


def train(model, pool, rng, history, seed):
    trainer = OdyssNetTrainer(model, device='cpu')
    trainer.loss_fn = next_token_loss
    holder = stateful_of(model)
    for episode in range(1, EPISODES + 1):
        forget(model)
        bios, asked = world(rng, pool, ('mix',))
        questions, answers = asked['mix']
        holder.commit_on = True
        trainer.train_batch(bios[:, :-1], bios[:, 1:], thinking_steps=steps(bios),
                            full_sequence=True)
        holder.commit_on = False
        targets = torch.full_like(questions[:, 1:], -100)
        for i, row in enumerate(answers):
            for at, _, value in row:
                targets[i, at] = value
        loss = trainer.train_batch(questions[:, :-1], targets,
                                   thinking_steps=steps(questions), full_sequence=True)
        history.record(**{f"answer_loss_seed_{seed}": loss})
        if episode % 100 == 0:
            print(f"  episode {episode:4d}   answer loss {loss:.3f}")
    holder.commit_on = True


@torch.no_grad()
def accuracy(model, questions, answers):
    model.eval()
    model.reset_state(questions.shape[0])
    logits, _ = model(questions[:, :-1], steps=steps(questions))
    model.train()
    right = sum(int(logits[i, at, ATTRS[a]:ATTRS[a] + VALUES].argmax()) + ATTRS[a] == v
                for i, row in enumerate(answers) for at, a, v in row)
    return right / sum(map(len, answers))


def evaluate(model, pool):
    rng = random.Random(1)
    holder = stateful_of(model)
    score = {arm: dict.fromkeys(KINDS, 0.0) for arm in ARMS}
    for _ in range(TEST_WORLDS):
        bios, asked = world(rng, pool, KINDS)
        for arm, (table, vault) in ARMS.items():
            forget(model, table=table)
            holder.commit_on = vault
            if table or vault:
                read_tokens(model, bios, seq_len=bios.shape[1], think_gap=THINK_GAP)
            holder.commit_on = False
            for kind, (questions, answers) in asked.items():
                score[arm][kind] += accuracy(model, questions, answers) / TEST_WORLDS
    holder.commit_on = True
    return score


# --------------------------------------------------------------------------- #

def main():
    print("OdyssNet: Reading Recall")
    set_seed(SEEDS[0])
    train_pool, test_pool = people()
    asked = TEST_WORLDS * STREAMS * PER_STREAM * len(ATTRS)
    print(f"Bios read at inference time, weights frozen; {asked} questions per "
          f"cell on {TEST_PEOPLE} people never trained on. Chance is {1 / VALUES:.3f}.")
    history = TrainingHistory()
    results = {}
    for seed in SEEDS:
        set_seed(seed)
        model = build()
        print(f"\nSeed {seed}: training to answer from what was read, "
              f"{sum(p.numel() for p in model.parameters())} parameters")
        train(model, train_pool, random.Random(seed), history, seed)
        results[seed] = evaluate(model, test_pool)
        print(f"  {'':<12}" + "".join(f"{kind:>8}" for kind in KINDS))
        for arm, row in results[seed].items():
            print(f"  {arm:<12}" + "".join(f"{row[kind]:>8.3f}" for kind in KINDS))

    print("\nVERDICT")
    chance = 1 / VALUES
    blank = all(max(r['no reading'].values()) < chance + 0.06 for r in results.values())
    verbatim = all(r['table']['same'] > 3 * chance for r in results.values())
    reworded = all(min(r['table']['para'], r['both']['para']) > chance + 0.08
                   for r in results.values())
    drift = max(abs(r['vault'][k] - r['no reading'][k]) for r in results.values()
                for k in KINDS)
    if blank and verbatim and reworded:
        print("  Read at inference time, the table answers the sentence it read and,")
        print("  less often, a question in other words, about people the weights never")
        print("  met. A question shares one row with the bio, the name's bigram, and")
        print("  that row carries the fact.")
    else:
        print("  Not reproduced on this run -- read the tables above.")
    print(f"  The vault alone stays within {drift:.3f} of no reading at all.")

    history.plot(title="Reading Recall Convergence")


if __name__ == "__main__":
    main()
