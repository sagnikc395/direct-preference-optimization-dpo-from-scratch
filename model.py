"""
Direct Preference Optimization (DPO) from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - log_softmax
import torch


def log_softmax(logits, axis=-1):
    # TODO: convert logits into numerically stable log-probabilities along axis
    logits_tensor = torch.as_tensor(logits,dtype=torch.float64)
    max_logits = logits_tensor.max(dim=axis,keepdim=True).values 
    shifted = logits_tensor - max_logits
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted),dim=axis,keepdim=True))

    result = shifted - log_sum_exp

    return result.numpy()

# Step 2 - softmax
import torch 

def softmax(logits, axis=-1):
    # TODO: Convert an array of logits into a probability distribution along a given axis
    logit_tensor = torch.as_tensor(logits,dtype=torch.float64)
    max_logit = torch.max(logit_tensor,dim=axis,keepdims=True).values
    remaining_logits = logit_tensor - max_logit 
    shifted_logits = torch.exp(remaining_logits)
    sum_of_remaining_logits = torch.sum(shifted_logits,dim=axis,keepdims=True)

    result = torch.div(shifted_logits , sum_of_remaining_logits)
    return result.numpy()

# Step 3 - gather_token_logprobs
import torch 
import numpy as np

def gather_token_logprobs(log_probs, token_ids):
    # TODO: Extract the log-probability of each observed token from a full vocab log-prob tensor...
    log_probs_t = torch.as_tensor(log_probs, dtype=torch.float64)
    token_ids_t = torch.as_tensor(token_ids, dtype=torch.long)
    # expanding token_ids with a trailing singleton axis so it has shape 
    index = token_ids_t.unsqueeze(-1).long()

    gathered = torch.gather(log_probs_t, dim=-1, index=index)

    target_log_probs = gathered.squeeze(-1)

    return target_log_probs.detach().cpu().numpy().astype(np.float64)

# Step 4 - masked_sequence_logprob
import torch 

def masked_sequence_logprob(token_logprobs, mask):
    # TODO: Sum per-token log-probabilities under a binary mask to obtain a single sequence log-probability per example.
    token_logprobs_torch = torch.as_tensor(token_logprobs)
    mask_torch = torch.as_tensor(mask)

    return torch.sum(token_logprobs_torch * mask_torch , dim=-1)

# Step 5 - init_policy_params
import numpy as np 

def init_policy_params(vocab_size, d_model, rng=None):
    # TODO: Initialize the policy language-model parameters with small random values
    if rng is None:
        rng = np.random.default_rng()
    
    embed = rng.normal(loc=0.0, scale=0.02, size=(vocab_size, d_model))
    W_out = rng.normal(loc=0.0, scale=0.02, size=(d_model, vocab_size))
    b_out = np.zeros(vocab_size, dtype=np.float64)
    
    return {
        "embed": embed,
        "W_out": W_out,
        "b_out": b_out,
    }

# Step 6 - policy_token_logits
def policy_token_logits(params, token_ids):
    # TODO: Compute next-token logits for every position from policy params and token ids.
    
    # extract the parameters 
    embeddings = params["embed"]
    w_out = params["W_out"]
    b_out = params.get("b_out",None)

    # gather embeddings 
    token_ids = np.asarray(token_ids,dtype=np.int64)
    hidden = embeddings[token_ids]
    d_model = hidden.shape[-1]

    # project the hidden states to vocab logits 
    if w_out.shape[0] == d_model:
        logits = hidden @ w_out 
    elif w_out.shape[1] == d_model:
        logits = hidden @ w_out.T 
    else:
        raise ValueError(
            f"Incompatible W_out shape {w_out.shape} for d_model={d_model}"
        )
    
    if b_out is not None: 
        logits = logits + b_out 
    
    return logits.astype(np.float64)

# Step 7 - policy_sequence_logprob
def policy_sequence_logprob(params, token_ids, mask):
    # TODO: Compute the total masked sequence log-probability under the current policy...
    logits = policy_token_logits(params,token_ids)
    log_probs = log_softmax(logits, axis=-1)

    token_logprobs = gather_token_logprobs(log_probs,token_ids)
    return masked_sequence_logprob(token_logprobs,mask)

# Step 8 - sequence_logprob_grad
def sequence_logprob_grad(params, token_ids, mask):
    # TODO: Compute gradients of the summed sequence log-probability w.r.t. params
    
    embed = params["embed"]
    w_out = params["W_out"]
    b_out = params["b_out"]

    token_ids = np.asarray(token_ids,dtype=np.int64)
    mask_arr = np.asarray(mask,dtype=np.float64)
    batch_size, seq_len = token_ids.shape 
    vocab_size = embed.shape[0]


    # forward pass 
    hidden = embed[token_ids]
    d_model = hidden.shape[-1]
    logits = policy_token_logits(params,token_ids)
    probs = softmax(logits,axis=-1)

    # d(log_prob_y) / d(logits_v)
    grad_logits = -probs.copy()
    batch_idx = np.arange(batch_size)[:,None]
    time_idx = np.arange(seq_len)[None,:]
    grad_logits[batch_idx,time_idx,token_ids] += 1.0
    grad_logits *= mask_arr[...,None]

    # gradients for b_out and W_out 
    grad_b_out = np.sum(grad_logits, axis=(0, 1)).astype(np.asarray(b_out).dtype)

    w_out_arr = np.asarray(w_out)
    if w_out_arr.shape[0] == d_model:
        grad_w_out = np.einsum("btd,btv->dv", hidden, grad_logits).astype(w_out_arr.dtype)
        grad_hidden = grad_logits @ w_out_arr.T  # (B, T, D)
    elif w_out_arr.shape[1] == d_model:
        grad_w_out = np.einsum("btv,btd->vd", grad_logits, hidden).astype(w_out_arr.dtype)
        grad_hidden = grad_logits @ w_out_arr  # (B, T, D)
    else:
        raise ValueError(
            f"Incompatible W_out shape {w_out_arr.shape} for d_model={d_model}"
        )

    # Scatter-add hidden gradients back to token embeddings
    grad_embed = np.zeros_like(embed, dtype=np.asarray(embed).dtype)
    np.add.at(grad_embed, token_ids, grad_hidden)

    return {
        "embed": grad_embed,
        "W_out": grad_w_out,
        "b_out": grad_b_out,
    }

# Step 9 - bradley_terry_loss
def bradley_terry_loss(reward_chosen, reward_rejected):
    # TODO: Compute the mean Bradley-Terry pairwise preference loss...
    
    r_chosen = np.asarray(reward_chosen,dtype=np.float64)
    r_rejected = np.asarray(reward_rejected,dtype=np.float64)

    # reward margins 
    margins = r_chosen - r_rejected

    # numerically stable log sigmoid 
    neg_log_sigmoid = np.logaddexp(0.0,-margins)
    return float(np.mean(neg_log_sigmoid))

# Step 10 - reward_accuracy
def reward_accuracy(reward_chosen, reward_rejected):
    # TODO: Fraction of pairs where chosen reward is strictly higher than rejected.
    r_chosen = np.asarray(reward_chosen, dtype=np.float64)
    r_rejected = np.asarray(reward_rejected,dtype=np.float64)

    return float(np.mean(r_chosen> r_rejected))

# Step 11 - build_preference_pairs
def build_preference_pairs(prompts, chosen_ids, rejected_ids, chosen_mask, rejected_mask):
    # TODO: Package raw arrays into a list of preference-pair dictionaries
    
    #convert stacked prompt and response arrays into DPO pref style 

    choosen_ids_arr = np.asarray(chosen_ids)
    rejected_ids_arr = np.asarray(rejected_ids)
    chosen_mask_arr = np.asarray(chosen_mask)
    rejected_mask_arr = np.asarray(rejected_mask)

    num_examples = choosen_ids_arr.shape[0]
    if isinstance(prompts, np.ndarray):
        prompt_list = prompts.tolist()
    else:
        prompt_list = list(prompts)

    pairs = []
    for i in range(num_examples):
        pairs.append(
            {
                "prompt":prompt_list[i],
                "chosen_ids":choosen_ids_arr[i],
                "rejected_ids":rejected_ids_arr[i],
                "chosen_mask":chosen_mask_arr[i],
                "rejected_mask":rejected_mask_arr[i],
            }
        )
    
    return pairs

# Step 12 - sample_preference_batch
def sample_preference_batch(pairs, batch_size, rng=None):
    # TODO: Sample a mini-batch of preference pairs for one training step.
    num_pairs = len(pairs)
    replace = batch_size > num_pairs
    indices = rng.choice(num_pairs,size=batch_size,replace=replace)
    sampled = [pairs[i] for i in indices]

    batch = {
        "chosen_ids": np.stack([p["chosen_ids"] for p in sampled], axis=0),
        "rejected_ids": np.stack([p["rejected_ids"] for p in sampled], axis=0),
        "chosen_mask": np.stack([p["chosen_mask"] for p in sampled], axis=0),
        "rejected_mask": np.stack([p["rejected_mask"] for p in sampled], axis=0),
    }

    if all("prompt" in p for p in sampled):
        first_prompt = sampled[0]["prompt"]
        if isinstance(first_prompt, np.ndarray):
            batch["prompt"] = np.stack([p["prompt"] for p in sampled], axis=0)
        else:
            batch["prompt"] = [p["prompt"] for p in sampled]

    return batch

# Step 13 - freeze_reference_logprobs
def freeze_reference_logprobs(ref_params, pairs):
    # TODO: Precompute and freeze reference-model sequence log-probabilities for every chosen and rejected response...
    frozen = []
    
    for pair in pairs :
        chosen_ids = pair['chosen_ids']
        chosen_mask = pair['chosen_mask']
        rejected_ids = pair['rejected_ids']
        rejected_mask = pair['rejected_mask']

        # policy_sequence_logprob extracts a batch dimensin (B,T)

        chosen_lp = policy_sequence_logprob(
            ref_params,
            np.asarray(chosen_ids)[None,:],
            np.asarray(chosen_mask)[None,:],
        )

        rejected_lp = policy_sequence_logprob(
            ref_params,
            np.asarray(rejected_ids)[None,:],
            np.asarray(rejected_mask)[None,:],
        )

        frozen.append(
            {
                "chosen":float(np.asarray(chosen_lp).reshape(-1)[0]),
                "rejected":float(np.asarray(rejected_lp).reshape(-1)[0]),
            }
        )

    return frozen

# Step 14 - policy_reference_logratio
def policy_reference_logratio(policy_logprob, reference_logprob):
    # TODO: Compute the per-sequence log-ratio log pi_theta(y) - log pi_ref(y)
    pi_theta = np.asarray(policy_logprob,dtype=np.float64)
    pi_Ref = np.asarray(reference_logprob, dtype=np.float64)

    return pi_theta - pi_Ref

# Step 15 - dpo_pair_margin
def dpo_pair_margin(policy_logprob_chosen, policy_logprob_rejected, ref_logprob_chosen, ref_logprob_rejected, beta):
    # TODO: Compute the scaled DPO pair margin for a batch of preference pairs
    chosen_logratio = policy_reference_logratio(
        policy_logprob_chosen, ref_logprob_chosen
    )

    rejectd_logratio = policy_reference_logratio(
        policy_logprob_rejected, ref_logprob_rejected
    )

    margin = float(beta) * (
        np.asarray(chosen_logratio,dtype=np.float64) - np.asarray(rejectd_logratio,dtype=np.float64)
    )

    return margin.reshape(-1)

# Step 16 - dpo_loss
def dpo_loss(policy_logprob_chosen, policy_logprob_rejected, ref_logprob_chosen, ref_logprob_rejected, beta):
    # TODO: return the mean logistic loss on the DPO pair margins as a scalar float
    margins = dpo_pair_margin(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )

    margins_arr = np.asarray(margins,dtype=np.float64)
    
    #mean logistic loss 
    loss = np.mean(np.logaddexp(0.0,-margins_arr))
    return float(loss)

# Step 17 - dpo_loss_grad
def dpo_loss_grad(params, batch, ref_logprobs_batch, beta):
    # TODO: Evaluate DPO loss and return parameter gradients for the policy
    chosen_ids = batch["chosen_ids"]
    chosen_mask = batch["chosen_mask"]
    rejected_ids = batch["rejected_ids"]
    rejected_mask = batch["rejected_mask"]


    if isinstance(ref_logprobs_batch, dict):
        ref_chosen = np.asarray(ref_logprobs_batch["chosen"], dtype=np.float64)
        ref_rejected = np.asarray(ref_logprobs_batch["rejected"], dtype=np.float64)
    else:
        ref_chosen = np.asarray(ref_logprobs_batch[0], dtype=np.float64)
        ref_rejected = np.asarray(ref_logprobs_batch[1], dtype=np.float64)

    # current policy seqeunce log-probs 
    pi_chosen = np.asarray(
        policy_sequence_logprob(params,chosen_ids,chosen_mask),dtype=np.float64
    )
    pi_rejected = np.asarray(
        policy_sequence_logprob(params,rejected_ids,rejected_mask),dtype=np.float64
    )

    # dpo pair margins and mean logistic loss 
    margins = np.asarray(
        dpo_pair_margin(pi_chosen,pi_rejected,ref_chosen,ref_rejected,beta),
        dtype=np.float64
    )

    batch_size = margins.shape[0]
    loss = float(np.mean(np.logaddexp(0.0, -margins)))

    # 3. d(loss)/d(margin_i) = -(1 / B) * sigmoid(-margin_i)
    # Numerically stable sigmoid(-m) = 1 / (1 + exp(m)) = exp(-logaddexp(0, m))
    dloss_dmargin = -(1.0 / batch_size) * np.exp(-np.logaddexp(0.0, margins))

    # Since margin_i = beta * (pi_chosen_i - pi_rejected_i):
    # d(loss)/d(pi_chosen_i)  =  beta * d(loss)/d(margin_i)
    # d(loss)/d(pi_rejected_i) = -beta * d(loss)/d(margin_i)
    beta_f = float(beta)
    grad_pi_chosen = beta_f * dloss_dmargin      # shape (B,)
    grad_pi_rejected = -beta_f * dloss_dmargin    # shape (B,)

    # 4. Sequence log-prob gradients wrt params: dict of (B, ...) or summed per-seq grads
    grads = {
        key: np.zeros_like(np.asarray(val), dtype=np.float64)
        for key, val in params.items()
    }

    for i in range(batch_size):
        g_c = sequence_logprob_grad(
            params, chosen_ids[i : i + 1], chosen_mask[i : i + 1]
        )
        g_r = sequence_logprob_grad(
            params, rejected_ids[i : i + 1], rejected_mask[i : i + 1]
        )

        for key in params:
            grads[key] += grad_pi_chosen[i] * np.asarray(g_c[key], dtype=np.float64)
            grads[key] += grad_pi_rejected[i] * np.asarray(g_r[key], dtype=np.float64)

    for key, val in params.items():
        grads[key] = grads[key].astype(np.asarray(val).dtype)

    return loss, grads

# Step 18 - dpo_train_step
def dpo_train_step(params, batch, ref_logprobs_batch, beta, learning_rate):
    # TODO: Execute one DPO gradient-descent update; return updated params + metrics
    loss, grads = dpo_loss_grad(params,batch,ref_logprobs_batch,beta)

    lr = float(learning_rate)
    updated_params = {}
    
    for key,val in params.items():
        param_arr = np.asarray(val)
        grad_arr = np.asarray(grads[key],dtype=np.float64)
        updated_params[key] = (param_arr.astype(np.float64) - lr * grad_arr).astype(
            param_arr.dtype
        )

    metrics = {
        "loss":float(loss),
    }

    return updated_params, metrics

# Step 19 - train_dpo
def train_dpo(params, pairs, ref_logprobs, beta, learning_rate, num_steps, batch_size, rng=None):
    # TODO: Sample batches, run DPO train steps, record per-step metrics.
    if rng is None:
        rng = np.random.default_rng()

    current_params = {
        key: np.asarray(val).copy() for key, val in params.items()
    }
    history = []
    num_pairs = len(pairs)
    replace = batch_size > num_pairs

    for step in range(num_steps):
        indices = rng.choice(num_pairs, size=batch_size, replace=replace)
        sampled_pairs = [pairs[i] for i in indices]

        batch = {
            "chosen_ids": np.stack(
                [np.asarray(p["chosen_ids"]) for p in sampled_pairs], axis=0
            ),
            "rejected_ids": np.stack(
                [np.asarray(p["rejected_ids"]) for p in sampled_pairs], axis=0
            ),
            "chosen_mask": np.stack(
                [np.asarray(p["chosen_mask"]) for p in sampled_pairs], axis=0
            ),
            "rejected_mask": np.stack(
                [np.asarray(p["rejected_mask"]) for p in sampled_pairs], axis=0
            ),
        }

        if isinstance(ref_logprobs, dict):
            ref_batch = {
                "chosen": np.asarray(ref_logprobs["chosen"])[indices],
                "rejected": np.asarray(ref_logprobs["rejected"])[indices],
            }
        else:
            ref_batch = {
                "chosen": np.asarray(
                    [ref_logprobs[i]["chosen"] for i in indices], dtype=np.float64
                ),
                "rejected": np.asarray(
                    [ref_logprobs[i]["rejected"] for i in indices], dtype=np.float64
                ),
            }

        current_params, step_metrics = dpo_train_step(
            current_params, batch, ref_batch, beta, learning_rate
        )

        record = dict(step_metrics)
        record.setdefault("step", step)
        history.append(record)

    return current_params, history

# Step 20 - length_normalized_logprob
import torch 

def length_normalized_logprob(seq_logprob, mask):
    # TODO: Normalize sequence log-probabilities by their valid token counts.
    seq_logprob_t = torch.as_tensor(seq_logprob)
    mask_t = torch.as_tensor(mask, device=seq_logprob_t.device)

    valid_counts = mask_t.sum(dim=-1).to(dtype=seq_logprob_t.dtype)
    safe_counts = torch.clamp(valid_counts, min=1.0)
    return seq_logprob_t / safe_counts

# Step 21 - ipo_loss
def ipo_loss(policy_logprob_chosen, policy_logprob_rejected, ref_logprob_chosen, ref_logprob_rejected, beta):
    # TODO: Evaluate mean squared IPO loss on unscaled log-ratio margins
    chosen_logratio = policy_reference_logratio(policy_logprob_chosen, ref_logprob_chosen)
    rejected_logratio = policy_reference_logratio(policy_logprob_rejected, ref_logprob_rejected)

    margin = torch.as_tensor(chosen_logratio) - torch.as_tensor(rejected_logratio)
    target = torch.as_tensor(1.0 / (2.0 * beta), dtype=margin.dtype, device=margin.device)

    return torch.mean((margin - target) ** 2)

# Step 22 - implicit_reward
def implicit_reward(policy_logprob, reference_logprob, beta):
    # TODO: return the vector of DPO implicit rewards for a batch of sequences
    log_ratio = policy_reference_logratio(policy_logprob,reference_logprob)
    return beta * log_ratio

# Step 23 - preference_accuracy
def preference_accuracy(policy_logprob_chosen, policy_logprob_rejected, ref_logprob_chosen, ref_logprob_rejected, beta):
    # TODO: fraction of pairs where chosen has higher implicit DPO reward
    reward_chosen = implicit_reward(policy_logprob_chosen,ref_logprob_chosen,beta)
    reward_rejected = implicit_reward(policy_logprob_rejected,ref_logprob_rejected,beta)
    return reward_accuracy(reward_chosen,reward_rejected)

# Step 24 - kl_to_reference
def kl_to_reference(policy_logprob, reference_logprob):
    # TODO: Estimate the mean KL divergence of the policy from the reference...
    log_ratio = policy_reference_logratio(policy_logprob,reference_logprob)
    return float(np.mean(log_ratio))

# Step 25 - reward_margin_stats
def reward_margin_stats(policy_logprob_chosen, policy_logprob_rejected, ref_logprob_chosen, ref_logprob_rejected, beta):
    # TODO: Summarize implicit-reward margins with mean, std, and frac positive.
    reward_chosen = implicit_reward(policy_logprob_chosen,ref_logprob_chosen,beta)
    reward_rejected = implicit_reward(policy_logprob_rejected,ref_logprob_rejected,beta)

    margins = np.asarray(reward_chosen) - np.asarray(reward_rejected)

    return {
        "mean_margin": float(np.mean(margins)),
        "std_margin":float(np.std(margins)),
        "frac_positive": float(np.mean(margins > 0)),
    }

# Step 26 - evaluate_dpo
def evaluate_dpo(params, pairs, ref_logprobs, beta: float) -> dict[str, float]:
    """Aggregate DPO evaluation metrics over a preference dataset."""
    policy_chosen_list = []
    policy_rejected_list = []

    for pair in pairs:
        policy_chosen_list.append(
            policy_sequence_logprob(params, pair["chosen_ids"], pair["chosen_mask"])
        )
        policy_rejected_list.append(
            policy_sequence_logprob(params, pair["rejected_ids"], pair["rejected_mask"])
        )

    policy_logprob_chosen = np.asarray(policy_chosen_list)
    policy_logprob_rejected = np.asarray(policy_rejected_list)

    if isinstance(ref_logprobs, dict):
        ref_logprob_chosen = np.asarray(ref_logprobs["chosen"])
        ref_logprob_rejected = np.asarray(ref_logprobs["rejected"])
    else:
        ref_logprob_chosen = np.asarray([item["chosen"] for item in ref_logprobs])
        ref_logprob_rejected = np.asarray([item["rejected"] for item in ref_logprobs])

    loss_val = dpo_loss(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )
    acc_val = preference_accuracy(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )

    all_policy_logprobs = np.concatenate([policy_logprob_chosen, policy_logprob_rejected])
    all_ref_logprobs = np.concatenate([ref_logprob_chosen, ref_logprob_rejected])
    kl_val = kl_to_reference(all_policy_logprobs, all_ref_logprobs)

    margin_stats = reward_margin_stats(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )

    return {
        "dpo_loss": float(loss_val),
        "preference_accuracy": float(acc_val),
        "kl_to_reference": float(kl_val),
        "mean_margin": float(margin_stats["mean_margin"]),
        "std_margin": float(margin_stats["std_margin"]),
        "frac_positive": float(margin_stats["frac_positive"]),
    }

# Step 27 - run_dpo_pipeline
import copy 
def run_dpo_pipeline(vocab_size, d_model, prompts, chosen_ids, rejected_ids, chosen_mask, rejected_mask, beta, learning_rate, num_steps, batch_size, rng=None):
    # TODO: Wire the full DPO pipeline end-to-end from raw arrays to eval...
    policy_params = init_policy_params(vocab_size, d_model, rng=rng)
    ref_params = copy.deepcopy(policy_params)

    pairs = build_preference_pairs(
        prompts,
        chosen_ids,
        rejected_ids,
        chosen_mask,
        rejected_mask,
    )
    ref_logprobs = freeze_reference_logprobs(ref_params, pairs)

    trained_params, history = train_dpo(
        policy_params,
        pairs,
        ref_logprobs,
        beta,
        learning_rate,
        num_steps,
        batch_size,
        rng=rng,
    )
    eval_metrics = evaluate_dpo(trained_params, pairs, ref_logprobs, beta)

    return {
        "params": trained_params,
        "history": history,
        "eval_metrics": eval_metrics,
    }

