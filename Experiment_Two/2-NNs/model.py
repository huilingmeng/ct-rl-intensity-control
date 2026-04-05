import torch
import torch.nn as nn
from torch.distributions import Bernoulli
import torch.nn.init as init


class Actor_Network(nn.Module):
    def __init__(self, time_state_dim, num_pros, width_layers, extended_consumption_matrix, ter_time):
        super(Actor_Network, self).__init__()
        layers = []
        input_dim = time_state_dim # time(1) + state(m) 
        for i in range(len(width_layers)):
            layers.append(nn.Linear(input_dim, width_layers[i]))
            layers.append(nn.ReLU())
            input_dim = width_layers[i]
        self.hidden_layers = nn.Sequential(*layers)
        

        self.product_logits = nn.Linear(width_layers[-1], num_pros)
        init.constant_(self.product_logits.weight, 0)
        init.constant_(self.product_logits.bias, 0)

        self.consumption_matrix = extended_consumption_matrix[:, :-1]
        self.ter_time = ter_time

    def forward(self, entropy_factor, current_time, current_state):
        # current_time: [batch_size_1, batch_size_2]; current_state: [batch_size_1, batch_size_2, m]

        time_state = torch.cat((current_time.unsqueeze(-1), current_state), dim=-1)       # [batch_size_1, batch_size_2, 1+m]
        x = self.hidden_layers(time_state)
        product_logits = self.product_logits(x)   # [batch_size_1, batch_size_2, n]
        product_logits = product_logits / entropy_factor    # [batch_size_1, batch_size_2, n]

        ava_product = (current_state.unsqueeze(-1) >= self.consumption_matrix).all(dim=-2)    # [batch_size_1, batch_size_2, n]

        product_probs = torch.sigmoid(product_logits)   # [batch_size_1, batch_size_2, n]
        product_probs = product_probs * ava_product    # [batch_size_1, batch_size_2, n]
        
        policy_distribution = Bernoulli(probs=product_probs)   # [batch_size_1, batch_size_2, n]
        return policy_distribution
    

class Critic_Network(nn.Module):
    def __init__(self, time_state_dim, width_layers, extended_consumption_matrix, ter_time):
        super(Critic_Network, self).__init__()
        layers = []
        input_dim = time_state_dim # time(1) + state(m) 
        for i in range(len(width_layers)):
            layers.append(nn.Linear(input_dim, width_layers[i]))
            layers.append(nn.ReLU())
            input_dim = width_layers[i]
        self.hidden_layers = nn.Sequential(*layers)
        
        self.value = nn.Linear(width_layers[-1], 1)

        self.consumption_matrix = extended_consumption_matrix[:, :-1]
        self.ter_time = ter_time

    def forward(self, current_time, current_state):
        # current_time: [batch_size_1, batch_size_2], length batch size; current_state: [batch_size_1, batch_size_2, m]
        time_state = torch.cat((current_time.unsqueeze(-1), current_state), dim=-1)       # [batch_size_1, batch_size_2, 1+m]
        x = self.hidden_layers(time_state)          # [batch_size_1, batch_size_2, 1]  
        ava_product = (current_state.unsqueeze(-1) >= self.consumption_matrix).all(dim=-2)    # [batch_size_1, batch_size_2, n]
        ava_time = (current_time < self.ter_time)   # [batch_size_1, batch_size_2]
        value = self.value(x).squeeze(-1) * ava_product.any(dim=-1) * ava_time   # [batch_size_1, batch_size_2]
        return value



def compute_loss(Actor_model, Critic_model, entropy_factor, extended_jump_time, extended_state_before_jump, extended_reward_jump, extended_action_before_jump, discrete_time, state_discrete, reverse_cum_reward_discrete, interval_discrete):
        # discrete_time, reverse_cum_reward_discrete, interval_discrete: [batch_size, discrete_grid+num_jumps -1]
        # action_before_jump: [batch_size, num_jumps, n]
        # jump_time: [batch_size, num_jumps]

        policy_distribution_discrete = Actor_model(entropy_factor, discrete_time, state_discrete)       #  [batch_size, discrete_grid+num_jumps -1, n]     
        entropy = policy_distribution_discrete.entropy().sum(dim=-1)    #  [batch_size, discrete_grid+num_jumps -1]
        entropy_dt = entropy * interval_discrete     #  [batch_size, discrete_grid+num_jumps -1]

        value_discrete = Critic_model(discrete_time, state_discrete)    #  [batch_size, discrete_grid+num_jumps -1]

        value_loss = ((reverse_cum_reward_discrete + entropy_factor * torch.cumsum(entropy_dt.detach().flip(dims=[-1]), dim=-1).flip(dims=[-1]) - value_discrete) ** 2 * interval_discrete).sum(dim=-1).mean()
        if extended_jump_time.shape[-1] == 1:
            policy_loss = - entropy_factor * entropy_dt.sum(dim=-1).mean()  # add negative sign to represent the loss
        else:
            jump_time = extended_jump_time[:, :-1]
            state_before_jump = extended_state_before_jump[:, :-1]
            state_after_jump = extended_state_before_jump[:, 1:]
            reward_jump = extended_reward_jump[:, :-1]
            action_before_jump = extended_action_before_jump[:, :-1]
            
            policy_distribution_jump = Actor_model(entropy_factor, jump_time, state_before_jump)   # [batch_size, num_jumps]
            action_log_probs = policy_distribution_jump.log_prob(action_before_jump).sum(dim=-1)   # [batch_size, num_jumps]

            with torch.no_grad():
                value_before_jump = Critic_model(jump_time, state_before_jump)
                value_after_jump = Critic_model(jump_time, state_after_jump)
                advantage_jump = value_after_jump + reward_jump - value_before_jump    # [batch_size, num_jumps]

            policy_loss = - ((action_log_probs * advantage_jump).sum(dim=-1) + entropy_factor * entropy_dt.sum(dim=-1)).mean()  # add negative sign to represent the loss
        return value_loss + policy_loss
