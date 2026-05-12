from src.agents.double_dqn_agent import DoubleDQNAgent
from src.networks.dueling_q_network import DuelingQNetwork


class DuelingDQNAgent(DoubleDQNAgent):
    network_cls = DuelingQNetwork
