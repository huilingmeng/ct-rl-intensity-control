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



def compute_loss(Actor_model, Critic_model, entropy_factor, delta_t,data_times_with_end, data_states_with_end, data_actions, data_rewards):
        # data_time_states_with_end: [batch_size, num_steps+1, 1+m]
        # data_action_log_probs: [batch_size, num_steps]
        # data_rewards: [batch_size, num_steps]


        data_times = data_times_with_end[:, :-1]        # [batch_size, num_steps]
        data_states = data_states_with_end[:, :-1, :]    # [batch_size, num_steps, m]

        policy_distribution = Actor_model(entropy_factor, data_times, data_states)       #  [batch_size, num_steps, n]    
        log_probs = policy_distribution.log_prob(data_actions).sum(dim=-1)     # [batch_size, ]

        entropy_dt = policy_distribution.entropy().sum(dim=-1) * delta_t   #  [batch_size, num_steps]

        value_pred = Critic_model(data_times_with_end, data_states_with_end)    #  [batch_size, num_steps+1]

        returns = torch.cumsum(data_rewards.flip(dims=[-1]) + entropy_factor * entropy_dt.detach(), dim=-1).flip(dims=[-1])    #  [batch_size, num_steps]


        value_loss = ((returns - value_pred[..., :-1]) ** 2).sum(dim=1).mean()

        with torch.no_grad():
            advantages = data_rewards + value_pred[..., 1:] - value_pred[..., :-1]    # [batch_size, num_steps]


        policy_loss = - (log_probs * advantages).sum(dim=1).mean()
        entropy_loss = - entropy_dt.sum(dim=1).mean()
        
        loss = value_loss + policy_loss + entropy_factor * entropy_loss
        
        return loss
