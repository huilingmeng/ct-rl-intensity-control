import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def arrival_rate_func(current_time, current_state, max_capacity, ter_time):
    base_rate = 0.5 + 0.3 * torch.sin(2*torch.pi * current_time / ter_time)

    return base_rate * (current_time < ter_time) * (current_state < max_capacity)

def departure_rate_func(current_time, current_state, ter_time):
    base_rate = 0.1 + 0.1 * current_time / ter_time
    return base_rate * (current_time < ter_time) * (current_state > 0)


def threshold_policy(threshold, current_state, max_capacity):
    return (current_state <= threshold) * (current_state < max_capacity)


# Generate the average revenues under threshold policy
def evaluate_threshold_policy(batch_size, threshold_value, max_total_rate, max_capacity, coefficient_1, coefficient_2, coefficient_3, ter_time, device):
    cum_reward = torch.zeros(batch_size, device=device)
    current_time = torch.zeros(batch_size, device=device)
    current_state = torch.zeros(batch_size, device=device)
    while True:
        interarrival_time = torch.distributions.Exponential(max_total_rate * torch.ones(batch_size, device=device)).sample()  # row vector, length batch_size
        start_time = current_time.clamp(max=ter_time)      # row vector, length batch_size
        current_time = current_time + interarrival_time.clamp_(min=1e-4)    # row vector, length batch_size
        end_time = current_time.clamp(max=ter_time)        # row vector, length batch_size
        action = threshold_policy(threshold_value, current_state, max_capacity)        # row vector, length batch_size
        accepted_arrival_weight = action * arrival_rate_func(current_time, current_state, max_capacity, ter_time)       # row vector, length batch_size
        departure_weight = departure_rate_func(current_time, current_state, ter_time)       # row vector, length batch_size

        other_weight = max_total_rate - accepted_arrival_weight - departure_weight
        selected_idx = torch.multinomial(torch.stack([departure_weight, other_weight, accepted_arrival_weight], dim=1), 1, replacement=True).squeeze(1) - 1      # row vector, value from -1 to 1

        cum_reward = cum_reward + coefficient_1 * (selected_idx == 1) + coefficient_2 * current_state * (end_time - start_time)

        if (current_time >= ter_time).all():
            cum_reward = cum_reward + coefficient_3 * current_state
            break

        current_state = current_state + selected_idx         # row vector, length batch_size

    
    from scipy.stats import t
    sem = cum_reward.std(unbiased=True) / torch.sqrt(torch.tensor(batch_size, device=device))
    confidence = 0.99
    degrees_freedom = batch_size - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem
    return cum_reward.mean(), half_interval 



ter_time = torch.tensor(20, device=device)      #  terminal time T

# maximum of arrival rate
max_arrival_rate = torch.tensor(0.8, device=device)
# maximum of departure rate
max_departure_rate = torch.tensor(0.2, device=device)

max_capacity = torch.tensor(10, device=device)

coefficient_1 = 10
coefficient_2 = -1
coefficient_3 = -0.1

max_total_rate = max_arrival_rate + max_departure_rate

num_evaluate_policy = 10000


for threshold_value in range(max_capacity + 1): 
    average_revenue, half_interval  = evaluate_threshold_policy(num_evaluate_policy, threshold_value, max_total_rate, max_capacity, coefficient_1, coefficient_2, coefficient_3, ter_time, device)
    print(f"threshold Policy - threshold_value: {threshold_value}; Average revenue: {average_revenue}; 99%-CI: {half_interval}")


