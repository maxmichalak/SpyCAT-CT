# Adapted from https://github.com/lucidrains/performer-pytorch
import torch
from torch import nn
import torch.nn.functional as F


def exists(val):
    return val is not None


def top_p(logits, thres=0.9):


    ### top p most likely tokens 
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)


    ### remove lowest probability  (under treshold)
    sorted_indices_to_remove = cum_probs > (1 - thres)
    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
    sorted_indices_to_remove[:, 0] = 0


    ### set removed tokens to -inf
    sorted_logits[sorted_indices_to_remove] = float('-inf')
    return sorted_logits.scatter(1, sorted_indices, sorted_logits)


def top_k(logits, thres=0.9):


    ### top k(threshold) most likely tokens
    k = int((1 - thres) * logits.shape[-1])
    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf'))
    probs.scatter_(1, ind, val)
    return probs


def repetition_penalty_fn(logits, ctx, theta=1.2):

    ### pentalty for repeated tokens ( VQ-Codes )
    w = torch.ones(logits.shape[-1], dtype=torch.float, device=logits.device)
    for i in torch.unique(ctx):
        w[i] = theta
    return logits / w


class AutoregressiveWrapper(nn.Module):
    def __init__(self, net, ignore_index=-100, pad_value=0):
        super().__init__()

        ### kept for compatibility with the original wrapper; current sequences need no padding
        self.pad_value = pad_value
        self.ignore_index = ignore_index

        self.net = net
        self.max_seq_len = net.max_seq_len

    @torch.no_grad()
    def evalseq(self, seq, custom_thrs=None, thr=0.001, len_mask=1025, max_logits=8192, eos_token=None, temperature=1., filter_logits_fn=top_k, filter_thres=0.9, **kwargs): 


        ###evaluates a sequence of target tokens and replaces unlikely ones
        ### seq: [1, 2049]
        was_training = self.net.training

        self.net.eval()

        ### get attention mask [1, 2049]
        input_mask = kwargs.pop('mask', None)

        if input_mask is None:
            input_mask = torch.full_like(seq, True, dtype=torch.bool, device=seq.device)


        ### External cross-attention context is not used in SpyCAT.
        hseq = seq.clone()

        lst_prob_t = []

        ### for every target token
        for i in range(len_mask, seq.shape[1]):
            x = hseq[:, :i]
            _input_mask = input_mask[:, :i]

            logits = self.net(x, mask=_input_mask, **kwargs)[:, -1, :]

            ### only consider the first 512 logits (VQ-Codes)
            logits = logits[:, :max_logits]

            ###get probabilities for each VQ-Code
            probs = F.softmax(logits / temperature, dim=-1)

            ### get the most likely VQ-Code id
            max_prob_pred, max_sample_pred = probs.max(dim=1)


            ###get the probability of the actual target token
            prob_t = probs[range(hseq[:, i].shape[0]), hseq[:, i]]


            ### replace token if its probability is below the threshold
            if custom_thrs is None:
                hseq[prob_t < thr, i] = max_sample_pred[prob_t < thr]
            else:
                hseq[prob_t < custom_thrs, i] = max_sample_pred[prob_t < custom_thrs]
            lst_prob_t.append(prob_t)

        self.net.train(was_training)
        return hseq, torch.stack(lst_prob_t)

    @torch.no_grad()
    def evalseq_parallel(self, seq, custom_thrs=None, thr=0.001, len_mask=1025, max_logits=8192, temperature=1., **kwargs):

        ### fast preview: score all observed target tokens in one teacher-forced pass
        was_training = self.net.training
        self.net.eval()

        input_mask = kwargs.pop('mask', None)
        if input_mask is None:
            input_mask = torch.full_like(seq, True, dtype=torch.bool, device=seq.device)


        ### output position i predicts sequence position i+1
        logits = self.net(seq[:, :-1], mask=input_mask[:, :-1], **kwargs)
        logits = logits[:, len_mask - 1:, :max_logits]
        probabilities = F.softmax(logits / temperature, dim=-1)

        target_tokens = seq[:, len_mask:]
        observed_probabilities = probabilities.gather(
            dim=-1,
            index=target_tokens.unsqueeze(-1),
        ).squeeze(-1)
        predicted_tokens = probabilities.argmax(dim=-1)

        threshold = thr if custom_thrs is None else custom_thrs
        corrected_seq = seq.clone()
        corrected_seq[:, len_mask:] = torch.where(
            observed_probabilities < threshold,
            predicted_tokens,
            target_tokens,
        )

        self.net.train(was_training)

        ### match evalseq output layout: [tokens, batch]
        return corrected_seq, observed_probabilities.transpose(0, 1)

    @torch.no_grad()
    def predseq(self, seq, len_preseq=1025, len_gen=1024, len_mask=1025, max_logits=8192, eos_token=None, temperature=1., filter_logits_fn=top_k, filter_thres=0.9, **kwargs):  

        ### predicts target tokens based on context tokens
        was_training = self.net.training

        self.net.eval()
        input_mask = kwargs.pop('mask', None)

        ### External cross-attention context is not used in SpyCAT.
        hseq = seq.clone()

        ### start a new cache for each slice batch
        cache = None
        try:
            for i in range(len_preseq, len_preseq + len_gen):
                ### process the context once, then only the last generated token
                x = hseq[:, :i] if cache is None else hseq[:, i - 1:i]
                _input_mask = None if input_mask is None else input_mask[:, :i]
                logits, cache = self.net.forward_cached(x, cache=cache, mask=_input_mask, **kwargs)

                ### only consider the first 512 logits (VQ-Codes)
                logits = logits[:, -1, :max_logits]

                ### get probabilities for each VQ-Code
                probs = F.softmax(logits / temperature, dim=-1)

                ### get the most likely VQ-Code id
                max_prob_pred, max_sample_pred = probs.max(dim=1, keepdim=True)

                ### add token to sequence
                hseq = torch.hstack([hseq, max_sample_pred])
        finally:
            self.net.train(was_training)
        return hseq

    @torch.no_grad()
    def generate(self, start_tokens, seq_len, eos_token=None, temperature=1., filter_logits_fn=top_k, filter_thres=0.9,
                 repetition_penalty=1.0, repetition_penalty_ctx=32, **kwargs):
        was_training = self.net.training
        num_dims = len(start_tokens.shape)

        if num_dims == 1:
            start_tokens = start_tokens[None, :]

        b, t = start_tokens.shape

        self.net.eval()
        out = start_tokens
        input_mask = kwargs.pop('mask', None)

        if input_mask is None:
            input_mask = torch.full_like(out, True, dtype=torch.bool, device=out.device)


        ### External cross-attention context is not used in SpyCAT.
        for _ in range(seq_len):
            x = out[:, -self.max_seq_len:]
            input_mask = input_mask[:, -self.max_seq_len:]
            logits = self.net(x, mask=input_mask, **kwargs)[:, -1, :]
            if repetition_penalty > 1.0:

                logits = repetition_penalty_fn(logits, out[:, -repetition_penalty_ctx:], theta=repetition_penalty)
            filtered_logits = filter_logits_fn(logits, thres=filter_thres)
            probs = F.softmax(filtered_logits / temperature, dim=-1)
            sample = torch.multinomial(probs, 1)

            out = torch.cat((out, sample), dim=-1)
            input_mask = F.pad(input_mask, (0, 1), value=True)

            if eos_token is not None and (sample == eos_token).all():
                break

        out = out[:, t:]

        if num_dims == 1:
            out = out.squeeze(0)

        self.net.train(was_training)
        return out

    def forward(self, x, context_length=1, **kwargs):
        xi = x[:, :-1]
        xo = x[:, 1:]


        ### help auto-solve an area of confusion around input masks in auto-regressive
        ### if user supplies a mask that is only off by one from the source sequence, resolve it for them
        mask = kwargs.pop('mask', None)
        if mask is not None and mask.shape[1] == x.shape[1]:
            mask = mask[:, :-1]
        kwargs.update(mask=mask)

        out = self.net(xi, **kwargs)

        ### only loss on the target tokens, not the context tokens
        loss = F.cross_entropy(out[:, context_length - 1:].transpose(1, 2),
                               xo[:, context_length - 1:], ignore_index=self.ignore_index)
        return loss
