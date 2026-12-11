class DiTConfig:
    def __init__(self,
                 d_model=256,
                 depth=6,
                 n_heads=8,
                 input_dim=24,
                 use_film_conditioning=True):
        self.d_model = d_model
        self.depth = depth
        self.n_heads = n_heads
        self.input_dim = input_dim
        self.use_film_conditioning = use_film_conditioning

class Config:
    def __init__(self):
        self.time_embed_dim=128
        self.dim_len=3
        self.embed_dim=128
        self.input_dim=24 # 8 coordinates (x,y,z)


        # Box attention layers configs
        self.num_layers_encoder=8
        self.box_embed_dim=128
        self.box_num_heads=8
        self.box_dropout=0.1
        self.box_ff_dim=512
        
        # decoder params
        self.num_layers_decoder=8
        self.decoder_num_heads=8
        self.decoder_dropout=0.1
        self.decoder_mlp_ratio=4.0