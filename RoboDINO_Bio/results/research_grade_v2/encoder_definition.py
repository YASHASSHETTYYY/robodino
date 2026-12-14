class SignalTokenizer(nn.Module):
    """Linear patch embedding + channel / temporal / modality embeddings.
    x: (B, C, T) -> tokens (B, N, D). `t_off` = index of the first patch of this crop inside the full window,
    so local crops keep the correct temporal positional embedding (and stay time-aligned across modalities)."""
    def __init__(self, n_ch, patch, n_patches, dim, mode="channel_time"):
        super().__init__()
        self.mode, self.patch, self.n_ch, self.n_patches = mode, patch, n_ch, n_patches
        if mode == "channel_time":
            self.proj = nn.Linear(patch, dim); self.ch_emb = nn.Parameter(torch.zeros(1, n_ch, 1, dim))
        elif mode == "time":
            self.proj = nn.Linear(n_ch * patch, dim); self.ch_emb = None
        else:
            raise ValueError(mode)
        self.t_emb = nn.Parameter(torch.zeros(1, 1, n_patches, dim)); self.mod_emb = nn.Parameter(torch.zeros(1, 1, dim))
        for p in (self.t_emb, self.mod_emb) + ((self.ch_emb,) if self.ch_emb is not None else ()):
            nn.init.trunc_normal_(p, std=0.02)
    def forward(self, x, t_off=0):
        B, C, T = x.shape
        assert C == self.n_ch and T % self.patch == 0, f"bad input shape {tuple(x.shape)}"
        P_ = T // self.patch; assert t_off + P_ <= self.n_patches
        xp = x.reshape(B, C, P_, self.patch)
        pos = self.t_emb[:, :, t_off:t_off + P_]
        if self.mode == "channel_time":
            tok = (self.proj(xp) + self.ch_emb + pos).reshape(B, C * P_, -1)
        else:
            tok = self.proj(xp.permute(0, 2, 1, 3).reshape(B, P_, C * self.patch)) + pos[0]
        return tok + self.mod_emb

class Attention(nn.Module):
    def __init__(self, dim, heads, drop=0.0):
        super().__init__(); self.h, self.drop = heads, drop
        self.qkv = nn.Linear(dim, 3 * dim); self.proj = nn.Linear(dim, dim)
    def forward(self, x, return_attn=False):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if return_attn:
            a = ((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5).softmax(-1); out = a @ v
        else:
            a = None; out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, N, D)), a

class CrossAttention(nn.Module):
    """Queries from x, keys/values from y."""
    def __init__(self, dim, heads):
        super().__init__(); self.h = heads
        self.q = nn.Linear(dim, dim); self.kv = nn.Linear(dim, 2 * dim); self.proj = nn.Linear(dim, dim)
    def forward(self, x, y, return_attn=False):
        B, Nq, D = x.shape; Nk = y.shape[1]
        q = self.q(x).reshape(B, Nq, self.h, D // self.h).transpose(1, 2)
        k, v = self.kv(y).reshape(B, Nk, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if return_attn:
            a = ((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5).softmax(-1); out = a @ v
        else:
            a = None; out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, Nq, D)), a

class MLP(nn.Module):
    def __init__(self, dim, ratio, drop=0.0):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Dropout(drop), nn.Linear(int(dim * ratio), dim), nn.Dropout(drop))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    """Pre-LayerNorm Transformer block: x + MHSA(LN(x)); x + FFN(LN(x))."""
    def __init__(self, dim, heads, ratio, drop):
        super().__init__(); self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.mlp = Attention(dim, heads, drop), MLP(dim, ratio, drop)
    def forward(self, x, return_attn=False):
        a, w = self.attn(self.n1(x), return_attn); x = x + a
        return x + self.mlp(self.n2(x)), w

class CrossBlock(nn.Module):
    """CLS-token cross-modal block: the CLS of one modality attends to the tokens of the other."""
    def __init__(self, dim, heads, ratio, drop):
        super().__init__(); self.nq, self.nk, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.mlp = CrossAttention(dim, heads), MLP(dim, ratio, drop)
    def forward(self, q_cls, kv_tokens, return_attn=False):
        a, w = self.attn(self.nq(q_cls), self.nk(kv_tokens), return_attn); q_cls = q_cls + a
        return q_cls + self.mlp(self.n2(q_cls)), w

class SignalEncoder(nn.Module):
    """Tokenizer + CLS token + L Transformer blocks. Returns (CLS feature, patch tokens, per-layer attention or [])."""
    def __init__(self, n_ch, patch, n_patches, mode, dim, depth, heads, ratio, drop):
        super().__init__()
        self.tok = SignalTokenizer(n_ch, patch, n_patches, dim, mode)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim)); nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, ratio, drop) for _ in range(depth)]); self.norm = nn.LayerNorm(dim)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
    def forward(self, x, t_off=0, return_attn=False):
        t = self.tok(x, t_off); t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1); attns = []
        for b in self.blocks:
            t, a = b(t, return_attn)
            if return_attn: attns.append(a)
        t = self.norm(t)
        return t[:, 0], t[:, 1:], attns
print("Building blocks defined.")