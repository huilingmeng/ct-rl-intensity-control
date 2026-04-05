import torch
from torch.distributions import Categorical



class Actor_Network:
    def __init__(self, init_actor_parameter_matrix, actor_polynomial_order, num_actions, ter_time, device):
        self.actor_parameter_matrix = init_actor_parameter_matrix.requires_grad_()
        self.actor_polynomial_order = actor_polynomial_order
        self.num_actions = num_actions

        self.ter_time = ter_time
        self.device = device

        
    def forward(self, entropy_factor, current_time):
        # actor_parameter_matrix: size [k, d+1]
        # current_time: size [batch_size, num_jumps]
        # current_state: size [batch_size, num_jumps, m]

        order_index = torch.arange(self.actor_polynomial_order + 1, device=self.device)

        time_polynomial = (1 - current_time / self.ter_time).unsqueeze(-1) ** order_index         # size: [batch_size, num_jumps, d+1]
        assortment_logits =  (self.actor_parameter_matrix * time_polynomial.unsqueeze(-2)).sum(dim=-1) / entropy_factor   # [batch_size, num_jumps, k]
        policy_distribution = Categorical(logits=assortment_logits)          

        return policy_distribution



    def parameters(self):
        return [self.actor_parameter_matrix]


    def __call__(self, entropy_factor, current_time):
        return self.forward(entropy_factor, current_time)







