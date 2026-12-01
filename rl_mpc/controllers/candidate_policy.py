"""Permutation-equivariant, masked candidate actor/critic for the selector contract."""
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution


class CandidateActorCriticPolicy(MultiInputActorCriticPolicy):
    def _build(self, lr_schedule):
        if self.action_space.n != 257:
            raise ValueError('candidate policy requires Discrete(257)')
        def encoder(width):
            return nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.context_encoder = encoder(39)
        self.candidate_encoder = encoder(16)
        self.score_head = nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        self.value_head = nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        for module in (self.context_encoder,self.candidate_encoder,self.score_head,self.value_head):
            module.apply(lambda m: self.init_weights(m,gain=np.sqrt(2)))
        self.init_weights(self.score_head[-1],gain=.01)
        self.init_weights(self.value_head[-1],gain=1.)
        self.optimizer = self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def encoded(self, obs):
        expected = dict(state=(36,),applied_command=(2,),remaining_time=(1,),
                        candidates=(256,16),action_mask=(257,))
        if set(obs) != set(expected):
            raise ValueError('unexpected policy observation fields')
        n = obs['state'].shape[0]
        for key, shape in expected.items():
            if tuple(obs[key].shape) != (n,*shape) or not th.isfinite(obs[key]).all():
                raise ValueError('invalid policy observation '+key)
        raw_mask = obs['action_mask']
        if not th.all((raw_mask==0)|(raw_mask==1)):
            raise ValueError('nonbinary mask')
        mask = raw_mask.bool()
        any_candidate = mask[:,:256].any(dim=1)
        active = mask.any(dim=1)
        if th.any(active & (mask[:,256] != ~any_candidate)):
            raise ValueError('system stop permission')
        context = self.context_encoder(th.cat([obs[k].float() for k in
                                              ('state','applied_command','remaining_time')],dim=1))
        candidates = self.candidate_encoder(obs['candidates'].float())
        valid = mask[:,:256,None].to(candidates.dtype)
        pooled = (candidates*valid).sum(dim=1)/valid.sum(dim=1).clamp_min(1)
        values = self.value_head(th.cat((context,pooled),dim=1))
        return context,candidates,values,mask

    def distribution_values(self, obs):
        context,candidates,values,mask = self.encoded(obs)
        if not mask.any(dim=1).all():
            raise ValueError('terminal observation has no action distribution')
        scores = self.score_head(th.cat((context[:,None,:].expand(-1,256,-1),candidates),dim=2)).squeeze(-1)
        logits = th.cat((scores,th.zeros_like(scores[:,:1])),dim=1)
        if not th.isfinite(logits).all() or not th.isfinite(values).all():
            raise ValueError('nonfinite policy output')
        distribution = CategoricalDistribution(257).proba_distribution(logits.masked_fill(~mask,-th.inf))
        return distribution,values

    def forward(self, obs, deterministic=False):
        distribution,values = self.distribution_values(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions,values,distribution.log_prob(actions)

    def get_distribution(self, obs):
        return self.distribution_values(obs)[0]

    def evaluate_actions(self, obs, actions):
        distribution,values = self.distribution_values(obs)
        actions = actions.long().flatten()
        mask = obs['action_mask'].bool()
        if (th.any(actions<0) or th.any(actions>=257)
                or not mask.gather(1,actions[:,None]).all()):
            raise ValueError('stored action is masked or out of range')
        return values,distribution.log_prob(actions),distribution.entropy()

    def predict_values(self, obs):
        values = self.encoded(obs)[2]
        if not th.isfinite(values).all():
            raise ValueError('nonfinite value')
        return values
