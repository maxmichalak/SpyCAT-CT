import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 512
LATENT_SIZE = 32
NUM_EMBEDDINGS = 512
EMBEDDING_DIM = 256


"""Input
[1, 1, 512, 512]

Encoder
[1, 256, 32, 32]

Code-IDs
[1, 32, 32]
= 1 images × 1024 Codes

quantized Latents
[1, 256, 32, 32]

Decoder
[1, 1, 512, 512]

Loss
reconstrucion loss + VQ loss"""


class VectorQuantizer(nn.Module):

    ### replaces every latent vector with the closest embedding vector in the codebook
    """
    Reference:
    [1] https://github.com/deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py
    """
    def __init__(self,
                 num_embeddings: int = NUM_EMBEDDINGS,
                 embedding_dim: int = EMBEDDING_DIM,
                 beta: float = 0.25):
        super(VectorQuantizer, self).__init__()
        if num_embeddings < 1:
            raise ValueError('The codebook must contain at least one entry.')
        self.K = num_embeddings ###=512
        self.D = embedding_dim ###=256
        self.beta = beta ###weight for commitment loss

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1 / self.K, 1 / self.K)

    def forward(self, latents):


        ### latents = e.g. [1, 256, 32, 32]
        latents = latents.permute(0, 2, 3, 1).contiguous() ###[B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D) # [BHW x D] [1*32*32, 256] = [1024, 256]


        ### euclidean squared distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(self.embedding.weight ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, self.embedding.weight.t()) # [BHW x K]


        ### min distance encoding  
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1) # [BHW, 1]


        ### one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.K, device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1) ### 1 where the closest embedding is [BHW x K] = [1024, 512]


        ###  
        ### from all 512 embeddings, the closest embedding given by encoding_one_hot is selected 
        ### and multiplied with the embedding weight[512, 256] to get the quantized latents
        quantized_latents = torch.matmul(encoding_one_hot, self.embedding.weight) ### so for all latent vectors, one embedding vector is selected [BHW, D] = [1024, 256]
        quantized_latents = quantized_latents.view(latents_shape) ### [B x H x W x D] = [1, 32, 32, 256]


        ### VQ Losses
        commitment_loss = F.mse_loss(quantized_latents.detach(), latents) ### loss for encoder: latent vectors should be close to the embedding vectors
        embedding_loss = F.mse_loss(quantized_latents, latents.detach()) ### loss for codebook: embedding vectors should be close to the latent vectors


        ### lower
        vq_loss = commitment_loss * self.beta + embedding_loss


        ### forward pass: decoder gets quantized latents, 
        ### backward pass: encoder gets gradients from the quantized latents  
        quantized_latents = latents + (quantized_latents - latents).detach()


        ### indicies used for codebook analysis
        encoding_inds = encoding_inds.view(latents_shape[:-1]) ### [B x H x W] = [1, 32, 32]
        return quantized_latents.permute(0, 3, 1, 2).contiguous(), vq_loss, encoding_inds 


class ResidualLayer(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int):
        super(ResidualLayer, self).__init__()
        self.resblock = nn.Sequential(nn.Conv2d(in_channels, out_channels,
                                                kernel_size=3, padding=1, bias=False),
                                      nn.ReLU(True),
                                      nn.Conv2d(out_channels, out_channels,
                                                kernel_size=1, bias=False))

    def forward(self, input):
        return input + self.resblock(input)


class VQVAE(nn.Module):

    def __init__(self,
                 in_channels=1,
                 embedding_dim=EMBEDDING_DIM,
                 num_embeddings=NUM_EMBEDDINGS,
                 hidden_dims=None,
                 beta: float = 0.25,
                 image_size: int = IMAGE_SIZE,
                 **kwargs) -> None:
        super(VQVAE, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.image_size = image_size
        self.beta = beta

        modules = []
        if hidden_dims is None:

            ### 512 -> 256 -> 128 -> 64 -> 32, also 32x32 = 1024 
            hidden_dims = [64, 128, 256, 256]


        ### Build Encoder
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size=4, stride=2, padding=1),
                    nn.LeakyReLU())
            )
            in_channels = h_dim

        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU())
        )

        for _ in range(6): ### 6 res blocks
            modules.append(ResidualLayer(in_channels, in_channels))
        modules.append(nn.LeakyReLU())

        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, embedding_dim,
                          kernel_size=1, stride=1),
                nn.LeakyReLU())
        )

        self.encoder = nn.Sequential(*modules)

        self.vq_layer = VectorQuantizer(num_embeddings,
                                        embedding_dim,
                                        self.beta)


        ### Build Decoder
        modules = []
        modules.append(
            nn.Sequential(
                nn.Conv2d(embedding_dim,
                          hidden_dims[-1],
                          kernel_size=3,
                          stride=1,
                          padding=1),
                nn.LeakyReLU())
        )

        for _ in range(6): ### 6 res blocks
            modules.append(ResidualLayer(hidden_dims[-1], hidden_dims[-1]))
        modules.append(nn.LeakyReLU())

        hidden_dims.reverse()

        for i in range(len(hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(hidden_dims[i],
                                       hidden_dims[i + 1],
                                       kernel_size=4,
                                       stride=2,
                                       padding=1),
                    nn.LeakyReLU())
            )

        modules.append(
            nn.Sequential(
                nn.ConvTranspose2d(hidden_dims[-1],
                                   out_channels=1,
                                   kernel_size=4,
                                   stride=2, padding=1)))

        self.decoder = nn.Sequential(*modules)

    def encode(self, input):


        ### input: tensor to encoder [B x D x H x W] = [1, 1, 512, 512]
        ### output:  latent codes [B x D x H x W] = [1, 256, 32, 32]
        result = self.encoder(input) 
        return [result]

    def decode(self, z):


        ### back to image space
        ### from latent codes [B x D x H x W] = [1, 256, 32, 32] to image space [B x D x H x W] = [1, 1, 512, 512]
        result = self.decoder(z)
        return result

    def forward(self, input):
        encoding = self.encode(input)[0]
        quantized_inputs, vq_loss, encoding_inds = self.vq_layer(encoding) 
        return [self.decode(quantized_inputs), quantized_inputs, vq_loss, encoding_inds]

    def loss_function(self, recons, input, vq_loss):

        recons_loss = F.mse_loss(recons, input)

        loss = recons_loss + vq_loss
        return {'loss': loss,
                'Reconstruction_Loss': recons_loss,
                'VQ_Loss':vq_loss}
