"""Gokaku model with training-time activation recomputation."""

from dlshogi.network.policy_value_network_exp__gokaku import PolicyValueNetwork as BaseNetwork


class PolicyValueNetwork(BaseNetwork):
    def __init__(self, blocks=10, channels=512, activation=None, fcl=256):
        super().__init__(blocks=blocks, channels=channels, activation=activation, fcl=fcl)
        # Each block contains no stochastic layers or BatchNorm. Its forward
        # can be recomputed during backward without altering running statistics.
        self.activation_checkpoint = True
