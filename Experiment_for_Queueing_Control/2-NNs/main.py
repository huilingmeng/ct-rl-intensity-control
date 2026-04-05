import torch
import torch.optim as optim
import wandb
import time

from model import Actor_Network, Critic_Network, compute_loss
from data import generate_data, data_processing, evaluate_policy

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ter_time = torch.tensor(20, device=device)      #  terminal time T
    # maximum of arrival rate
    max_arrival_rate = torch.tensor(0.8, device=device)
    # maximum of departure rate
    max_departure_rate = torch.tensor(0.2, device=device)

    max_total_rate = max_arrival_rate + max_departure_rate
    max_capacity = torch.tensor(10, device=device)
    
    coefficient_1 = 10
    coefficient_2 = -1
    coefficient_3 = -0.1

    # Set the time grid step size for numerical integration over time t
    delta_t = 0.01

    Actor_learning_rate = 1e-5
    Critic_learning_rate = 3e-2
    entropy_factor = 1e-3


    actor_model = Actor_Network(2, [8, 8], max_capacity, ter_time, device)
    critic_model = Critic_Network(2, [8, 8], coefficient_3, ter_time)
    actor_model.to(device)
    critic_model.to(device)

    actor_optimizer = optim.Adam(actor_model.parameters(), lr=Actor_learning_rate)
    critic_optimizer = optim.Adam(critic_model.parameters(), lr=Critic_learning_rate)
    

    num_evaluate_policy = 10000
    num_generate_data = 100


    config = {'Actor_learning_rate': Actor_learning_rate,
              'Critic_learning_rate': Critic_learning_rate,
              'entropy_factor': entropy_factor, 
              'num_generate_data': num_generate_data
              }
    

    wandb.init(project="Experiment_for_Queueing_Control", name="2-NNs", config=config, save_code=True)


    time_cost = 0
    num_iters = 50000
    for iter in range(num_iters):
        with torch.no_grad():
            actor_model.eval()
            critic_model.eval()
            if iter % 100 == 0:
                average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, max_total_rate, max_capacity, coefficient_1, coefficient_2, coefficient_3, ter_time, device)
                wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=iter * num_generate_data)

            generate_data_start_time = time.time()
            extended_jump_time, extended_state_before_jump, extended_action_before_jump, extended_reward_jump = generate_data(num_generate_data, actor_model, entropy_factor, max_total_rate, max_capacity, ter_time, device)
            discrete_time, state_discrete, interval_discrete, reverse_cum_reward_discrete = data_processing(delta_t, extended_jump_time, extended_state_before_jump, extended_reward_jump, ter_time, device)


        actor_model.train()
        critic_model.train()
        loss = compute_loss(actor_model, critic_model, entropy_factor, extended_jump_time, extended_state_before_jump, extended_action_before_jump, extended_reward_jump, discrete_time, state_discrete, interval_discrete, reverse_cum_reward_discrete, coefficient_1, coefficient_2, coefficient_3)

        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()

        loss.backward()
        actor_optimizer.step()
        critic_optimizer.step()

        iter_end_time = time.time()

        time_cost += (iter_end_time - generate_data_start_time)

        wandb.log({"time_cost": time_cost}, step=iter * num_generate_data)


    with torch.no_grad():
        actor_model.eval()
        critic_model.eval()
        average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, max_total_rate, max_capacity, coefficient_1, coefficient_2, coefficient_3, ter_time, device)  
        wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=num_iters * num_generate_data)

    wandb.finish()
