"""A small character-level transformer trained on tinyshakespeare.txt, used from Lesson 16 on.

It is the model of Lesson 15, with dropout, a longer window and a longer training.
    import tinygpt; model = tinygpt.load()        # the trained weights in tinygpt.pt
    python tinygpt.py                             # trains it again (about an hour on a laptop)
"""
import pathlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).parent
text = (HERE / "tinyshakespeare.txt").read_text()
chars = sorted(set(text)); index = {c: i for i, c in enumerate(chars)}; V = len(chars)
encode = lambda s: torch.tensor([index[c] for c in s])
decode = lambda ids: "".join(chars[int(i)] for i in ids)
ids = encode(text); cut = int(0.9 * len(ids)); train_ids, val_ids = ids[:cut], ids[cut:]      # the split of Lessons 13 and 15


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h, self.qkv, self.out = h, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        Q, K, W = [a.view(B, T, self.h, d // self.h).transpose(1, 2) for a in self.qkv(x).chunk(3, dim=-1)]
        return self.out(F.scaled_dot_product_attention(Q, K, W, is_causal=True).transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__(); self.norm1, self.norm2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)
        self.att, self.mlp = Attention(d, h), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.drop(self.att(self.norm1(x)))
        return x + self.drop(self.mlp(self.norm2(x)))


class Transformer(nn.Module):
    def __init__(self, V=V, T_max=128, d=160, h=5, layers=4, dropout=0.0):
        super().__init__(); self.T_max = T_max
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T_max, d)
        self.blocks, self.norm, self.head = nn.Sequential(*[Block(d, h, dropout) for _ in range(layers)]), nn.LayerNorm(d), nn.Linear(d, V)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, 0.02)

    def hidden(self, idx):
        return self.norm(self.blocks(self.tok(idx) + self.pos(torch.arange(idx.shape[1]))))

    def forward(self, idx):
        return self.head(self.hidden(idx))


def lm_loss(model, tokens):
    return F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())


def windows(data, batch, T):
    return data[torch.randint(len(data) - T, (batch, 1)) + torch.arange(T)]


def train(model, steps, batch=32, lr=3e-3, data=None, report=0):
    data = train_ids if data is None else data; model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    for i in range(steps):
        loss = lm_loss(model, windows(data, batch, model.T_max + 1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if report and (i + 1) % report == 0:
            print(i + 1, f"held-out {bits(model, val_ids):.3f}  training {bits(model, train_ids):.3f} bits per character", flush=True); model.train()
    model.eval(); return model


@torch.no_grad()
def bits(model, data, skip=16):
    """Bits per character, for positions with at least `skip` characters of context. Uses at most the first 100,000 characters."""
    model.eval(); T = model.T_max; n = min((len(data) - 1) // T, 100_000 // T)
    X, Y = data[:n * T].view(n, T), data[1:n * T + 1].view(n, T)
    loss = torch.cat([F.cross_entropy(model(x).transpose(1, 2), y, reduction="none") for x, y in zip(X.split(100), Y.split(100))])
    return loss[:, skip:].mean().item() / np.log(2)


def load():
    model = Transformer()
    model.load_state_dict({k: v.float() for k, v in torch.load(HERE / "tinygpt.pt", weights_only=True).items()})
    return model.eval()


if __name__ == "__main__":
    torch.manual_seed(0)
    model = train(Transformer(dropout=0.15), 7000, report=500)
    torch.save({k: v.half() for k, v in model.state_dict().items()}, HERE / "tinygpt.pt")
