import torch
from torch.distributions import Categorical



class Actor_Network:
    def __init__(self, init_actor_parameter_matrix, actor_polynomial_order, num_of_product, action_space, extended_consumption_matrix, ter_time, device):
        self.actor_parameter_matrix = init_actor_parameter_matrix.requires_grad_()
        self.actor_polynomial_order = actor_polynomial_order
        self.num_of_product = num_of_product
        self.action_space = action_space
        self.action_space_product = self.action_space.unsqueeze(-1) * self.action_space.unsqueeze(-2)   # size: [2^n, n, n]

        self.consumption_matrix = extended_consumption_matrix[:, :-1]
        self.ter_time = ter_time
        self.device = device
                
    def forward(self, entropy_factor, current_time, current_state):
        # actor_parameter_matrix: size [n, n, d+1]
        # action_space: [2^n, n]
        # current_time: size [batch_size, num_jumps]
        # current_state: size [batch_size, num_jumps, m]

        order_index = torch.arange(self.actor_polynomial_order + 1, device=self.device)

        time_polynomial = (1 - current_time / self.ter_time).unsqueeze(-1) ** order_index         # size: [batch_size, num_jumps, d+1]

        parameter_action_product = (self.actor_parameter_matrix.unsqueeze(0) * self.action_space_product.unsqueeze(-1)).sum(dim=(1, 2))      # size: [2^n, d+1]
        assortment_logits =  (parameter_action_product * time_polynomial.unsqueeze(-2)).sum(dim=-1) / entropy_factor   # [batch_size, num_jumps, 2^n]

        ava_product = (current_state.unsqueeze(-1) >= self.consumption_matrix).all(dim=-2)        # binary, [batch_size, num_jumps, n]
        ava_assortment = (self.action_space <= ava_product.unsqueeze(-2)).all(dim=-1)         # binary, [batch_size, num_jumps, 2^n]

        # all available assortment 
        assortment_logits = torch.where(ava_assortment, assortment_logits, float('-inf'))      # size:[batch size, num_jumps, 2^n]

        policy_distribution = Categorical(logits=assortment_logits)         

        return policy_distribution
    

    def parameters(self):
        return [self.actor_parameter_matrix]


    def __call__(self, entropy_factor, current_time, current_state):
        return self.forward(entropy_factor, current_time, current_state)
    

