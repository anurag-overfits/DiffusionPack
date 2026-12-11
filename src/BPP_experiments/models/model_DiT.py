import torch
import torch.nn as nn
import torch.nn.functional as F
try:  # flash-attn is optional: it is CUDA-only and needs fp16/bf16 inputs
    from flash_attn.modules.mha import FlashSelfAttention, FlashCrossAttention
    HAS_FLASH_ATTN = True
except Exception:  # pragma: no cover - depends on the local install
    HAS_FLASH_ATTN = False


def _use_flash(x):
    """flash-attn only runs on CUDA half/bfloat tensors; otherwise fall back to
    torch's scaled_dot_product_attention, which is numerically equivalent and
    uses the very same projection weights (the flash modules have no parameters)."""
    return HAS_FLASH_ATTN and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)
from torch.amp import autocast
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.models.layers import TimeStepEmbedding


CUBE_CORNERS = torch.tensor([
        [-1, -1, -1],
        [-1, -1,  1],
        [-1,  1, -1],
        [-1,  1,  1],
        [ 1, -1, -1],
        [ 1, -1,  1],
        [ 1,  1, -1],
        [ 1,  1,  1],
        ], dtype=torch.float32) 


class FlashSelfAttnBlock(nn.Module):
    def __init__(self, config: DiTConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.dim = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = self.dim // self.n_heads

        self.qkv_proj = nn.Linear(self.dim, 3 * self.dim)
        self.flash_attn = FlashSelfAttention(causal=False) if HAS_FLASH_ATTN else None
        self.out_proj = nn.Linear(self.dim, self.dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv_proj(x).view(B, N, 3, self.n_heads, self.head_dim)
        if _use_flash(qkv):
            out = self.flash_attn(qkv)
        else:
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))  # (B,H,N,d)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        return self.out_proj(out.reshape(B, N, D))


class FlashCrossAttnBlock(nn.Module):
    def __init__(self, config: DiTConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0

        self.dim = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = self.dim // self.n_heads

        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)

        self.flash_attn = FlashCrossAttention(causal=False) if HAS_FLASH_ATTN else None

    def forward(self, q_input, kv_input):
        B, Nq, _ = q_input.shape
        Nk = kv_input.shape[1]

        Q = self.q_proj(q_input).view(B, Nq, self.n_heads, self.head_dim)
        K = self.k_proj(kv_input).view(B, Nk, self.n_heads, self.head_dim)
        V = self.v_proj(kv_input).view(B, Nk, self.n_heads, self.head_dim)
        if _use_flash(Q):
            out = self.flash_attn(Q, torch.stack([K, V], dim=2))
        else:
            out = F.scaled_dot_product_attention(
                Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)
            ).transpose(1, 2)
        return self.out_proj(out.reshape(B, Nq, self.dim))


class DiTLayer(nn.Module):
    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        dim = config.d_model
        n_heads = config.n_heads

        self.use_film_conditioning = config.use_film_conditioning

        self.self_attn = FlashSelfAttnBlock(config)
        self.cross_attn = FlashCrossAttnBlock(config)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

        if self.use_film_conditioning:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 6 * dim)
            )

    def forward(self, x, cond, time_emb):
        B, N, D = x.shape

        if self.use_film_conditioning:
            time_out = self.time_mlp(time_emb)  # [B, 6D]
            gamma1, beta1, gamma2, beta2, gamma3, beta3 = time_out.chunk(6, dim=-1)
            x = x + self.self_attn(self.norm1(x) * (1 + gamma1) + beta1)
            x = x + self.cross_attn(self.norm2(x) * (1 + gamma2) + beta2, cond)
            x = x + self.ff(self.norm3(x) * (1 + gamma3) + beta3)
        else:
            x = x + self.self_attn(self.norm1(x + time_emb))
            x = x + self.cross_attn(self.norm2(x + time_emb), cond + time_emb)
            x = x + self.ff(self.norm3(x + time_emb))
        return x


class CuboidDiTDenoiser(nn.Module):
    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        d_model = config.d_model

        self.embed = nn.Linear(config.input_dim, d_model)
        self.dim_embed = nn.Linear(3, d_model)
        self.time_embed_layer=TimeStepEmbedding(d_model)

        self.blocks = nn.ModuleList([
            DiTLayer(config) for _ in range(config.depth)
        ])

        self.centroid_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3)
        )

    def convert_to_vertices(self,centroids, dimensions):
        # broadcast precomputed corners to correct device & dtype
        corners = CUBE_CORNERS.to(device=centroids.device, dtype=centroids.dtype)  # [8, 3]

        # scale by half dimensions (since corners go from -1 to 1)
        half_dims = dimensions.unsqueeze(2) / 2  # [B, N, 1, 3]
        verts = centroids.unsqueeze(2) + half_dims * corners  # [B, N, 8, 3]

        return verts

    def forward(self, centroids, dimensions, t_step):
        vertices = self.convert_to_vertices(centroids, dimensions)
        vertices = vertices.view(vertices.size(0), vertices.size(1), -1)

        x = self.embed(vertices)
        time_embedding = self.time_embed_layer(t_step).unsqueeze(1)
        x = x + time_embedding

        cond = self.dim_embed(dimensions)

        for block in self.blocks:
            x = block(x, cond, time_embedding)

        return self.centroid_head(x)


# ---- Example Usage ---- #
if __name__ == "__main__":
    BS, seq_len = 2, 10
    config = DiTConfig(d_model=128, depth=2, n_heads=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    centroids = torch.randn(BS, seq_len, 3, device=device).half()
    dimensions = torch.abs(torch.randn(BS, seq_len, 3, device=device)).half()
    time_step=torch.randint(1,1000,(BS,),device=device)

    model = CuboidDiTDenoiser(config).to(device).half()

    onnx_program = torch.onnx.export(model, (centroids,dimensions,time_step), dynamo=True)

    with torch.no_grad(), autocast("cuda", enabled=True, dtype=torch.float16):
        out = model(centroids, dimensions, time_step)

    print("Output shape:", out.shape)  # Expected: [BS, seq_len, 3]
