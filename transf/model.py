import torch
from vae import VQVAE, LATENT_SIZE, IMAGE_SIZE
from transformer import TransformerLM
from auto import AutoregressiveWrapper
from dataset import Z_POSITION_BINS


NUM_SLICE_CODES = LATENT_SIZE * LATENT_SIZE ### 1024
NUM_METADATA_TOKENS = 1
CONTEXT_LENGTH = NUM_METADATA_TOKENS + NUM_SLICE_CODES


class SliceTransformer(torch.nn.Module):

    def __init__(self, args):
        super(SliceTransformer, self).__init__()

        vae_checkpoint = torch.load(args.vae_checkpoint, map_location='cpu')
        if isinstance(vae_checkpoint, dict) and 'model_state_dict' in vae_checkpoint:
            vae_checkpoint = vae_checkpoint['model_state_dict']

        self.num_emb = vae_checkpoint['vq_layer.embedding.weight'].shape[0] ###512
        requested_size = getattr(args, 'num_emb', None)
        if requested_size is not None and requested_size != self.num_emb:
            raise ValueError(
                f'Requested codebook size {requested_size}, but the VQ-VAE checkpoint '
                f'contains {self.num_emb} entries. Use a matching checkpoint or omit --num_emb.'
            )

        vqvae = VQVAE(num_embeddings=self.num_emb)
        vqvae.load_state_dict(vae_checkpoint)

        ### freeze VQVAE parameters
        for param in vqvae.parameters():
            param.requires_grad = False
        vqvae.eval()
        self.vqvae = vqvae

        transformer = TransformerLM(
            ### 512 VQ codes + 32 possible metadata ids + 0 padding token
            num_tokens=self.num_emb + Z_POSITION_BINS,
            num_output_tokens=self.num_emb,
            max_seq_len=CONTEXT_LENGTH + NUM_SLICE_CODES,
            dim=512, # dimension 
            depth=6, # layers 
            heads=8, # heads 
            causal=True, ### auto-regressive or not -> if yes, can only see previous tokens
        )

        transformer = AutoregressiveWrapper(transformer)
        self.transformer = transformer

    def train(self, mode=True):
        super(SliceTransformer, self).train(mode)

        ### freeze VQVAE parameters during training
        self.vqvae.eval()
        return self

    def forward(self, x, xn, z_positions):
        ### used in training
        if xn.ndim != 5 or xn.shape[1] != 1:
            raise ValueError('Expected exactly one neighboring slice per target.')
        bs, ns, cs, height, width = xn.shape ### batch, neighbors, dimension

        if (cs, height, width) != (1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'Expected [batch, 1, 1, 512, 512], got {xn.shape}.')
        
        if z_positions.shape != (bs, 1) or z_positions.dtype != torch.long:
            raise ValueError('Expected one integer Z-token ID per sample: [batch, 1].')
        
        if torch.any((z_positions < self.num_emb) | (z_positions >= self.num_emb + Z_POSITION_BINS)):
            raise ValueError(
                f'Z-token IDs must be between {self.num_emb} and '
                f'{self.num_emb + Z_POSITION_BINS - 1}; add the codebook offset in pl.py.'
            )
        if x.shape != (bs, 1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'Expected [batch, 1, 512, 512], got {x.shape}.')

        _xn = xn.reshape(bs * ns, cs, height, width)

        with torch.no_grad():
            encoding = self.vqvae.encode(x)[0]
            _, _, encoding_inds_i = self.vqvae.vq_layer(encoding)

            encoding = self.vqvae.encode(_xn)[0]
            _, _, encoding_inds_r = self.vqvae.vq_layer(encoding)

        encoding_inds_r = encoding_inds_r.reshape(bs, ns, LATENT_SIZE, LATENT_SIZE)

        ###flatten 
        flatten_encoding_inds_i = encoding_inds_i.reshape(bs, -1) ### [1,32,32] -> [1,1024]
        flatten_encoding_inds_r = encoding_inds_r.reshape(bs, -1) ### [1,1,32,32] -> [1,1024]
        flatten_encoding_inds = torch.cat([z_positions.to(x.device), flatten_encoding_inds_r, flatten_encoding_inds_i], dim=1) ### [1,1] + [1,1024] + [1,1024] -> [1,2049]

        loss_transf = self.transformer(flatten_encoding_inds, context_length=CONTEXT_LENGTH)
        return loss_transf

    @torch.no_grad()
    def forward_eval(self, x, xn, z_positions, custom_thrs=None, fast_eval=False):
        ### used for anamoly maps
        if xn.ndim != 5 or xn.shape[1] != 1:
            raise ValueError('Expected exactly one neighboring slice per target.')
        bs, ns, cs, height, width = xn.shape
        if (cs, height, width) != (1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'Expected [batch, 1, 1, 512, 512], got {xn.shape}.')
        if z_positions.shape != (bs, 1) or z_positions.dtype != torch.long:
            raise ValueError('Expected one integer Z-token ID per sample: [batch, 1].')
        if torch.any((z_positions < self.num_emb) | (z_positions >= self.num_emb + Z_POSITION_BINS)):
            raise ValueError(
                f'Z-token IDs must be between {self.num_emb} and '
                f'{self.num_emb + Z_POSITION_BINS - 1}; add the codebook offset in pl.py.'
            )
        if x.shape != (bs, 1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'Expected [batch, 1, 512, 512], got {x.shape}.')

        _xn = xn.reshape(bs * ns, cs, height, width)

        encoding = self.vqvae.encode(x)[0]
        quantized_inputs_i, _, encoding_inds_i = self.vqvae.vq_layer(encoding)

        encoding = self.vqvae.encode(_xn)[0]
        _, _, encoding_inds_r = self.vqvae.vq_layer(encoding)

        encoding_inds_r = encoding_inds_r.reshape(bs, ns, LATENT_SIZE, LATENT_SIZE)

        ###flatten 
        flatten_encoding_inds_i = encoding_inds_i.reshape(bs, -1) ### [1,32,32] -> [1,1024]
        flatten_encoding_inds_r = encoding_inds_r.reshape(bs, -1) ### [1,1,32,32] -> [1,1024]
        flatten_encoding_inds = torch.cat([z_positions.to(x.device), flatten_encoding_inds_r, flatten_encoding_inds_i], dim=1) ### [1,1] + [1,1024] + [1,1024] -> [1,2049]

        if fast_eval:
            flatten_encoding_inds_c, _lst_probs = self.transformer.evalseq_parallel(
                flatten_encoding_inds,
                custom_thrs=custom_thrs,
                len_mask=CONTEXT_LENGTH,
                max_logits=self.num_emb,
            )
        else:
            flatten_encoding_inds_c, _lst_probs = self.transformer.evalseq(
                flatten_encoding_inds,
                custom_thrs=custom_thrs,
                len_mask=CONTEXT_LENGTH,
                max_logits=self.num_emb,
            )
        flatten_encoding_inds_c = flatten_encoding_inds_c[:, CONTEXT_LENGTH:]

        ###from [1, 1024] to [1, 32, 32]
        encoding_inds_c = flatten_encoding_inds_c.reshape(bs, LATENT_SIZE, LATENT_SIZE)
        ### ids to vectors [1, 32, 32] -> [1, 32, 32, 256]
        quantized_inputs_c = self.vqvae.vq_layer.embedding(encoding_inds_c)
        quantized_inputs_c = quantized_inputs_c.permute(0, 3, 1, 2).contiguous() ### [1, 32, 32, 256] -> [1, 256, 32, 32]

        ### [1, 1, 512, 512], [1, 1, 512, 512], [1, 1024 ]
        return self.vqvae.decode(quantized_inputs_i), self.vqvae.decode(quantized_inputs_c), _lst_probs.transpose(0, 1)

    @torch.no_grad()
    def forward_pred(self, xn, z_positions):
        if xn.ndim != 5 or xn.shape[1] != 1:
            raise ValueError('Expected exactly one neighboring slice per target.')
        bs, ns, cs, height, width = xn.shape
        if (cs, height, width) != (1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'Expected [batch, 1, 1, 512, 512], got {xn.shape}.')
        if z_positions.shape != (bs, 1) or z_positions.dtype != torch.long:
            raise ValueError('Expected one integer Z-token ID per sample: [batch, 1].')
        if torch.any((z_positions < self.num_emb) | (z_positions >= self.num_emb + Z_POSITION_BINS)):
            raise ValueError(
                f'Z-token IDs must be between {self.num_emb} and '
                f'{self.num_emb + Z_POSITION_BINS - 1}; add the codebook offset in pl.py.'
            )

        _xn = xn.reshape(bs * ns, cs, height, width)
        encoding = self.vqvae.encode(_xn)[0]
        _, _, encoding_inds = self.vqvae.vq_layer(encoding)

        encoding_inds_r = encoding_inds.reshape(bs, ns, LATENT_SIZE, LATENT_SIZE)
        flatten_encoding_inds_r = encoding_inds_r.reshape(bs, -1)
        flatten_encoding_inds = torch.cat([z_positions.to(xn.device), flatten_encoding_inds_r], dim=1)

        flatten_encoding_inds_c = self.transformer.predseq(
            flatten_encoding_inds,
            len_preseq=CONTEXT_LENGTH,
            len_gen=NUM_SLICE_CODES,
            max_logits=self.num_emb,
        )
        flatten_encoding_inds_c = flatten_encoding_inds_c[:, CONTEXT_LENGTH:]

        ###from [1, 1024] to [1, 32, 32]
        encoding_inds_c = flatten_encoding_inds_c.reshape(bs, LATENT_SIZE, LATENT_SIZE)
        ### ids to vectors [1, 32, 32] -> [1, 32, 32, 256]
        quantized_inputs_c = self.vqvae.vq_layer.embedding(encoding_inds_c)
        quantized_inputs_c = quantized_inputs_c.permute(0, 3, 1, 2).contiguous()

        ### [1, 1, 512, 512]
        return self.vqvae.decode(quantized_inputs_c)
