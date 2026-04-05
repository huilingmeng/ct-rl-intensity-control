import torch
import torch.nn as nn
from torch.distributions import Bernoulli
import torch.nn.init as init


class Actor_Network(nn.Module):
    def __init__(self, time_state_dim, width_layers, max_capacity, ter_time, device):
        super(Actor_Network, self).__init__()
        layers = []
        input_dim = time_state_dim # time(1) + state(1) 
        for i in range(len(width_layers)):
            layers.append(nn.Linear(input_dim, width_layers[i]))
            layers.append(nn.ReLU())
            input_dim = width_layers[i]
        self.hidden_layers = nn.Sequential(*layers)
        

        self.action_logits = nn.Linear(width_layers[-1], 1)
        init.constant_(self.action_logits.weight, 0)
        init.constant_(self.action_logits.bias, 0)
        self.max_capacity = max_capacity
        self.ter_time = ter_time
        self.device = device

    def forward(self, entropy_factor, current_time, current_state):
       # current_time, current_state : [batch_size_1, batch_size_2]
        time_state = torch.cat((current_time.unsqueeze(-1), current_state.unsqueeze(-1)), dim=-1)   # [batch_size_1, batch_size_2, 2]
        x = self.hidden_layers(time_state)
        action_logits = self.action_logits(x) 
        action_logits = action_logits / entropy_factor
        ava_time_state = (current_time < self.ter_time) * (current_state < self.max_capacity)  # [batch_size_1, batch_size_2] 
        action_probs = torch.sigmoid(action_logits)     # [batch_size_1, batch_size_2, 1] 
        action_probs = action_probs.squeeze(-1) * ava_time_state      # [batch_size_1, batch_size_2]
        policy_distribution = Bernoulli(probs=action_probs)   # [batch_size_1, batch_size_2]
        return policy_distribution


    

class Critic_Network(nn.Module):
    def __init__(self, time_state_dim, width_layers, coefficient_3, ter_time):
        super(Critic_Network, self).__init__()
        layers = []
        input_dim = time_state_dim # time(1) + state(1) 
        for i in range(len(width_layers)):
            layers.append(nn.Linear(input_dim, width_layers[i]))
            layers.append(nn.ReLU())
            input_dim = width_layers[i]
        self.hidden_layers = nn.Sequential(*layers)
        
        self.value = nn.Linear(width_layers[-1], 1)


        self.coefficient_3 = coefficient_3
        self.ter_time = ter_time

    def forward(self, current_time, current_state):
        # current_time, current_state: [batch_size_1, batch_size_2]

        time_state = torch.cat((current_time.unsqueeze(-1), current_state.unsqueeze(-1)), dim=-1)    # [batch_size_1, batch_size_2, 2]
        x = self.hidden_layers(time_state)       # [batch_size_1, batch_size_2, 1]
        ava_time = (current_time < self.ter_time)    # [batch_size_1, batch_size_2]
        
        # self.value(x): [batch_size_1, batch_size_2, 1]
        value = torch.where(ava_time, self.value(x).squeeze(-1), self.coefficient_3 * current_state)

        return value




def compute_loss(Actor_model, Critic_model, entropy_factor, extended_jump_time, extended_state_before_jump, extended_action_before_jump, extended_reward_jump, discrete_time, state_discrete, interval_discrete, reverse_cum_reward_discrete, coefficient_1, coefficient_2, coefficient_3):
        # extended_jump_time, extended_state_before_jump, action_idx_before_jump, extended_reward_jump: [batch_size, num_jumps]
        # discrete_time, state_discrete, interval_discrete, reverse_cum_reward_discrete: #  [batch_size, discrete_grid+num_jumps -1]

        policy_distribution_discrete = Actor_model(entropy_factor, discrete_time, state_discrete)        
        entropy = policy_distribution_discrete.entropy()           #  [batch_size, discrete_grid+num_jumps -1]
        entropy_dt = entropy * interval_discrete                   #  [batch_size, discrete_grid+num_jumps -1]

        first_reward_arrival =  coefficient_1 * reverse_cum_reward_discrete     #  [batch_size, discrete_grid+num_jumps -1]
        second_reward_dt = coefficient_2 * state_discrete * interval_discrete + entropy_factor * entropy_dt

        value_discrete = Critic_model(discrete_time, state_discrete)            #  [batch_size, discrete_grid+num_jumps -1]

        value_loss = ((first_reward_arrival + torch.cumsum(second_reward_dt.detach().flip(dims=[-1]), dim=-1).flip(dims=[-1]) + coefficient_3 * extended_state_before_jump[:, -1:] - value_discrete) ** 2 * interval_discrete).sum(dim=-1).mean()

        if extended_jump_time.shape[-1] == 1:
            policy_loss = - entropy_factor * entropy_dt.sum(dim=-1).mean()  # add negative sign to represent the loss
        else:
            jump_time = extended_jump_time[:, :-1]
            state_before_jump = extended_state_before_jump[:, :-1]
            state_after_jump = extended_state_before_jump[:, 1:]
            reward_jump = extended_reward_jump[:, :-1]
            action_before_jump = extended_action_before_jump[:, :-1]


            policy_distribution_jump = Actor_model(entropy_factor, jump_time, state_before_jump)
            action_log_probs = policy_distribution_jump.log_prob(action_before_jump)    # [batch_size, num_jumps]
      
            with torch.no_grad():
                value_before_jump = Critic_model(jump_time, state_before_jump)
                value_after_jump = Critic_model(jump_time, state_after_jump)
                advantage_jump = value_after_jump + coefficient_1 * reward_jump - value_before_jump     # [batch_size, num_jumps]
                advantage_jump = torch.where(state_after_jump - state_before_jump == 1, advantage_jump, 0)


            policy_loss = - ((action_log_probs * advantage_jump).sum(dim=-1) + entropy_factor * entropy_dt.sum(dim=-1)).mean()  # add negative sign to represent the loss
        return value_loss + policy_loss 
